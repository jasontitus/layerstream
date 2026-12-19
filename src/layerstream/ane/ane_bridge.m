// Apple Neural Engine (ANE) Direct MIL 1x1 Conv Bridge + Accelerate AMX Fallback
// Zero Metal.framework dependency — safe for strict GPU/ANE co-execution under gpu-lock.sh.

#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dispatch/dispatch.h>
#import <dlfcn.h>
#import <fcntl.h>
#import <float.h>
#import <limits.h>
#import <math.h>
#import <objc/message.h>
#import <objc/runtime.h>
#import <pthread.h>
#import <stdatomic.h>
#import <stdint.h>
#import <stdlib.h>
#import <string.h>
#import <sys/file.h>
#import <unistd.h>

#define ANE_S_TILE 64
#define ANE_MODE_FP16 0
#define ANE_MODE_W8 1
#define ANE_BACKEND_NONE 0
#define ANE_BACKEND_HW 1
#define ANE_BACKEND_AMX 2
#define ANE_QOS_DEFAULT 21

typedef struct {
    int32_t has_ane;
    int32_t num_anes;
    int32_t num_ane_cores;
    int32_t compile_count;
    char arch[32];
    char product[64];
    char build[32];
} ane_device_info_t;

typedef struct __attribute__((packed)) {
    uint32_t count;
    uint32_t version;
    uint8_t reserved[56];
} ane_blob_global_header_t;
_Static_assert(sizeof(ane_blob_global_header_t) == 64, "global header must be 64 bytes");

typedef struct __attribute__((packed)) {
    uint32_t sentinel;       // 0xDEADBEEF
    uint32_t mil_dtype;      // 1 = FP16, 2 = FP32, 3 = UInt8, 4 = Int8
    uint64_t size_in_bytes;  // 64-bit payload byte length
    uint64_t data_offset;    // 64-bit absolute byte offset from start of weight.bin
    uint8_t reserved[40];
} ane_blob_chunk_header_t;
_Static_assert(sizeof(ane_blob_chunk_header_t) == 64, "chunk header must be 64 bytes");

typedef struct ane_tile_handle {
    int32_t c_in;
    int32_t c_out;
    int32_t mode;
    int32_t backend;  // ANE_BACKEND_HW or ANE_BACKEND_AMX
    int32_t die_hint;
    double weight_scale;  // Power-of-two Cauchy-Schwarz tile norm factor S_tile
    float *w_eff_f32;     // [c_out, c_in] exact effective dequantized FP32 weights
    IOSurfaceRef in_surf;
    IOSurfaceRef out_surf;
    CFTypeRef cf_model;    // retained _ANEInMemoryModel*
    CFTypeRef cf_request;  // retained _ANERequest*
    int32_t surfaces_mapped;
    char last_error[256];
} ane_tile_handle_t;

static atomic_int g_compile_count = 0;
static void *g_ane_fw_handle = NULL;
static pthread_mutex_t g_stage_mutex = PTHREAD_MUTEX_INITIALIZER;

static inline size_t align64(size_t n) {
    return (n + 63ULL) & ~63ULL;
}

static void ensure_ane_framework_loaded(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        g_ane_fw_handle = dlopen(
            "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
            RTLD_LAZY | RTLD_LOCAL
        );
    });
}

static void copy_nsstring(NSString *s, char *dst, size_t cap) {
    if (!dst || cap == 0) return;
    dst[0] = '\0';
    if (!s) return;
    const char *utf8 = [s UTF8String];
    if (utf8) {
        strncpy(dst, utf8, cap - 1);
        dst[cap - 1] = '\0';
    }
}

static int acquire_hex_flock(NSString *hexId) {
    if (!hexId || [hexId length] == 0) return -1;
    NSString *lockPath = [NSTemporaryDirectory()
        stringByAppendingPathComponent:[NSString stringWithFormat:@"ls_ane_%@.lock", hexId]];
    int fd = open([lockPath fileSystemRepresentation], O_CREAT | O_RDWR, 0666);
    if (fd < 0) return -1;
    if (flock(fd, LOCK_EX) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

static void release_hex_flock(int fd) {
    if (fd >= 0) {
        flock(fd, LOCK_UN);
        close(fd);
    }
}

int32_t ane_get_compile_count(void) {
    return atomic_load(&g_compile_count);
}

void ane_query_device_info(ane_device_info_t *out) {
    if (!out) return;
    memset(out, 0, sizeof(*out));
    out->compile_count = atomic_load(&g_compile_count);
    ensure_ane_framework_loaded();

    Class di = objc_getClass("_ANEDeviceInfo");
    if (!di) return;

    @autoreleasepool {
        @try {
            SEL selHas = sel_registerName("hasANE");
            SEL selNum = sel_registerName("numANEs");
            SEL selCores = sel_registerName("numANECores");
            SEL selArch = sel_registerName("aneArchitectureType");
            SEL selProd = sel_registerName("productName");
            SEL selBuild = sel_registerName("buildVersion");

            if ([di respondsToSelector:selHas]) {
                BOOL has = ((BOOL (*)(id, SEL))objc_msgSend)(di, selHas);
                out->has_ane = has ? 1 : 0;
            }
            if ([di respondsToSelector:selNum]) {
                NSInteger n = ((NSInteger (*)(id, SEL))objc_msgSend)(di, selNum);
                out->num_anes = (int32_t)n;
            }
            if ([di respondsToSelector:selCores]) {
                NSInteger c = ((NSInteger (*)(id, SEL))objc_msgSend)(di, selCores);
                out->num_ane_cores = (int32_t)c;
            }
            if ([di respondsToSelector:selArch]) {
                NSString *s = ((id (*)(id, SEL))objc_msgSend)(di, selArch);
                copy_nsstring(s, out->arch, sizeof(out->arch));
            }
            if ([di respondsToSelector:selProd]) {
                NSString *s = ((id (*)(id, SEL))objc_msgSend)(di, selProd);
                copy_nsstring(s, out->product, sizeof(out->product));
            }
            if ([di respondsToSelector:selBuild]) {
                NSString *s = ((id (*)(id, SEL))objc_msgSend)(di, selBuild);
                copy_nsstring(s, out->build, sizeof(out->build));
            }
        } @catch (NSException *ex) {
            out->has_ane = 0;
        }
    }
}

static IOSurfaceRef create_fp16_surface(int32_t channels, int32_t spatial) {
    size_t bpe = sizeof(uint16_t);
    size_t bpr = align64((size_t)spatial * bpe);
    size_t alloc_size = bpr * (size_t)channels;
    NSDictionary *props = @{
        (id)kIOSurfaceWidth : @(spatial),
        (id)kIOSurfaceHeight : @(channels),
        (id)kIOSurfaceBytesPerElement : @(bpe),
        (id)kIOSurfaceBytesPerRow : @(bpr),
        (id)kIOSurfaceAllocSize : @(alloc_size),
        (id)kIOSurfacePixelFormat : @(0),
    };
    return IOSurfaceCreate((__bridge CFDictionaryRef)props);
}

static NSData *build_fp16_weight_blob(
    const float *w_f32,
    int32_t c_out,
    int32_t c_in,
    double s_tile,
    float *w_eff_out
) {
    size_t elems = (size_t)c_out * (size_t)c_in;
    size_t raw_bytes = elems * sizeof(uint16_t);
    size_t padded_bytes = align64(raw_bytes);
    size_t total_bytes = 128 + padded_bytes;

    uint8_t *buf = (uint8_t *)calloc(1, total_bytes);
    if (!buf) return nil;

    ane_blob_global_header_t *gh = (ane_blob_global_header_t *)buf;
    gh->count = 1;
    gh->version = 2;

    ane_blob_chunk_header_t *ch = (ane_blob_chunk_header_t *)(buf + 64);
    ch->sentinel = 0xDEADBEEFU;
    ch->mil_dtype = 1U;  // Float16
    ch->size_in_bytes = (uint64_t)raw_bytes;
    ch->data_offset = 128ULL;

    _Float16 *dst = (_Float16 *)(buf + 128);
    double inv_s = 1.0 / s_tile;
    for (size_t i = 0; i < elems; i++) {
        _Float16 h = (_Float16)((double)w_f32[i] * inv_s);
        dst[i] = h;
        if (w_eff_out) {
            w_eff_out[i] = (float)((double)h * s_tile);
        }
    }

    return [NSData dataWithBytesNoCopy:buf length:total_bytes freeWhenDone:YES];
}

static NSData *build_w8_weight_blob(
    const float *w_f32,
    int32_t c_out,
    int32_t c_in,
    double s_tile,
    float *w_eff_out,
    uint64_t *out_hdr_q,
    uint64_t *out_hdr_s,
    uint64_t *out_hdr_z
) {
    size_t q_raw = (size_t)c_out * (size_t)c_in * sizeof(int8_t);
    size_t q_pad = align64(q_raw);
    size_t s_raw = (size_t)c_out * sizeof(uint16_t);
    size_t s_pad = align64(s_raw);
    size_t z_raw = (size_t)c_out * sizeof(int8_t);
    size_t z_pad = align64(z_raw);

    uint64_t hdr_q = 64ULL;
    uint64_t dat_q = hdr_q + 64ULL;
    uint64_t hdr_s = dat_q + (uint64_t)q_pad;
    uint64_t dat_s = hdr_s + 64ULL;
    uint64_t hdr_z = dat_s + (uint64_t)s_pad;
    uint64_t dat_z = hdr_z + 64ULL;
    size_t total_bytes = (size_t)dat_z + z_pad;

    uint8_t *buf = (uint8_t *)calloc(1, total_bytes);
    if (!buf) return nil;

    ane_blob_global_header_t *gh = (ane_blob_global_header_t *)buf;
    gh->count = 3;
    gh->version = 2;

    ane_blob_chunk_header_t *ch_q = (ane_blob_chunk_header_t *)(buf + hdr_q);
    ch_q->sentinel = 0xDEADBEEFU;
    ch_q->mil_dtype = 4U;  // Int8
    ch_q->size_in_bytes = (uint64_t)q_raw;
    ch_q->data_offset = dat_q;

    ane_blob_chunk_header_t *ch_s = (ane_blob_chunk_header_t *)(buf + hdr_s);
    ch_s->sentinel = 0xDEADBEEFU;
    ch_s->mil_dtype = 1U;  // Float16
    ch_s->size_in_bytes = (uint64_t)s_raw;
    ch_s->data_offset = dat_s;

    ane_blob_chunk_header_t *ch_z = (ane_blob_chunk_header_t *)(buf + hdr_z);
    ch_z->sentinel = 0xDEADBEEFU;
    ch_z->mil_dtype = 4U;  // Int8
    ch_z->size_in_bytes = (uint64_t)z_raw;
    ch_z->data_offset = dat_z;

    int8_t *q_ptr = (int8_t *)(buf + dat_q);
    _Float16 *s_ptr = (_Float16 *)(buf + dat_s);
    int8_t *z_ptr = (int8_t *)(buf + dat_z);

    double inv_tile = 1.0 / s_tile;
    for (int32_t r = 0; r < c_out; r++) {
        const float *row = w_f32 + (size_t)r * (size_t)c_in;
        double amax = 0.0;
        for (int32_t c = 0; c < c_in; c++) {
            double v = fabs((double)row[c] * inv_tile);
            if (v > amax) amax = v;
        }
        double sc = amax / 127.0;
        if (sc < 1e-3) sc = 1e-3;
        _Float16 sc_h = (_Float16)sc;
        double sc_eff = (double)sc_h;
        s_ptr[r] = sc_h;
        z_ptr[r] = 0;

        int8_t *q_row = q_ptr + (size_t)r * (size_t)c_in;
        float *eff_row = w_eff_out ? (w_eff_out + (size_t)r * (size_t)c_in) : NULL;
        for (int32_t c = 0; c < c_in; c++) {
            double scaled = ((double)row[c] * inv_tile) / sc_eff;
            long qi = lround(scaled);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            q_row[c] = (int8_t)qi;
            if (eff_row) {
                _Float16 deq_h = (_Float16)((double)qi * sc_eff);
                eff_row[c] = (float)((double)deq_h * s_tile);
            }
        }
    }

    *out_hdr_q = hdr_q;
    *out_hdr_s = hdr_s;
    *out_hdr_z = hdr_z;
    return [NSData dataWithBytesNoCopy:buf length:total_bytes freeWhenDone:YES];
}

static NSString *build_fp16_conv_mil(int32_t c_in, int32_t c_out, int32_t spatial) {
    return [NSString stringWithFormat:
        @"program(1.3)\n"
        @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        @"{\"coremltools-version\", \"9.0\"}})]\n"
        @"{\n"
        @"    func main<ios17>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        @"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
        @"        tensor<fp16, [%d, %d, 1, 1]> W = const()[name = string(\"W\"), "
        @"val = tensor<fp16, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(64)))];\n"
        @"        tensor<fp16, [1, %d, 1, %d]> y = conv(dilations = dl, groups = gr, pad = pd, "
        @"pad_type = pt, strides = st, weight = W, x = x)[name = string(\"out\")];\n"
        @"    } -> (y);\n"
        @"}\n",
        c_in, spatial, c_out, c_in, c_out, c_in, c_out, spatial];
}

static NSString *build_w8_conv_mil(
    int32_t c_in,
    int32_t c_out,
    int32_t spatial,
    uint64_t hdr_q,
    uint64_t hdr_s,
    uint64_t hdr_z
) {
    return [NSString stringWithFormat:
        @"program(1.3)\n"
        @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
        @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
        @"{\"coremltools-version\", \"9.0\"}})]\n"
        @"{\n"
        @"    func main<ios17>(tensor<fp16, [1, %d, 1, %d]> x) {\n"
        @"        string pt = const()[name = string(\"pt\"), val = string(\"valid\")];\n"
        @"        tensor<int32, [2]> st = const()[name = string(\"st\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"        tensor<int32, [4]> pd = const()[name = string(\"pd\"), val = tensor<int32, [4]>([0, 0, 0, 0])];\n"
        @"        tensor<int32, [2]> dl = const()[name = string(\"dl\"), val = tensor<int32, [2]>([1, 1])];\n"
        @"        int32 gr = const()[name = string(\"gr\"), val = int32(1)];\n"
        @"        tensor<fp16, [%d, %d, 1, 1]> W = constexpr_affine_dequantize("
        @"axis = int32(0), "
        @"quantized_data = tensor<int8, [%d, %d, 1, 1]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu))), "
        @"scale = tensor<fp16, [%d]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu))), "
        @"zero_point = tensor<int8, [%d]>(BLOBFILE(path = string(\"@model_path/weights/weight.bin\"), offset = uint64(%llu))))"
        @"[name = string(\"W\")];\n"
        @"        tensor<fp16, [1, %d, 1, %d]> y = conv(dilations = dl, groups = gr, pad = pd, "
        @"pad_type = pt, strides = st, weight = W, x = x)[name = string(\"out\")];\n"
        @"    } -> (y);\n"
        @"}\n",
        c_in, spatial,
        c_out, c_in,
        c_out, c_in, (unsigned long long)hdr_q,
        c_out, (unsigned long long)hdr_s,
        c_out, (unsigned long long)hdr_z,
        c_out, spatial];
}

static void cleanup_hw_model(ane_tile_handle_t *h) {
    if (!h) return;
    @autoreleasepool {
        @try {
            id model = h->cf_model ? (__bridge id)h->cf_model : nil;
            id req = h->cf_request ? (__bridge id)h->cf_request : nil;
            if (model && req && h->surfaces_mapped) {
                SEL selUnmap = sel_registerName("unmapIOSurfacesWithRequest:");
                if ([model respondsToSelector:selUnmap]) {
                    ((void (*)(id, SEL, id))objc_msgSend)(model, selUnmap, req);
                }
                h->surfaces_mapped = 0;
            }
            if (model) {
                NSString *hexId = nil;
                SEL selHex = sel_registerName("hexStringIdentifier");
                if ([model respondsToSelector:selHex]) {
                    hexId = ((id (*)(id, SEL))objc_msgSend)(model, selHex);
                }
                SEL selUnload = sel_registerName("unloadWithQoS:error:");
                if ([model respondsToSelector:selUnload]) {
                    NSError *err = nil;
                    ((BOOL (*)(id, SEL, unsigned int, NSError **))objc_msgSend)(model, selUnload, ANE_QOS_DEFAULT, &err);
                }
                pthread_mutex_lock(&g_stage_mutex);
                int lock_fd = acquire_hex_flock(hexId);
                SEL selPurge = sel_registerName("purgeCompiledModel");
                if ([model respondsToSelector:selPurge]) {
                    ((void (*)(id, SEL))objc_msgSend)(model, selPurge);
                }
                if (hexId && [hexId length] > 0) {
                    NSString *localPath = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
                    if (localPath && [localPath length] > 8) {
                        [[NSFileManager defaultManager] removeItemAtPath:localPath error:nil];
                    }
                }
                release_hex_flock(lock_fd);
                pthread_mutex_unlock(&g_stage_mutex);
            }
        } @catch (NSException *ex) {
            h->surfaces_mapped = 0;
        }
        if (h->cf_request) {
            CFRelease(h->cf_request);
            h->cf_request = NULL;
        }
        if (h->cf_model) {
            CFRelease(h->cf_model);
            h->cf_model = NULL;
        }
    }
    if (h->in_surf) {
        CFRelease(h->in_surf);
        h->in_surf = NULL;
    }
    if (h->out_surf) {
        CFRelease(h->out_surf);
        h->out_surf = NULL;
    }
}

static BOOL try_compile_and_load_hw(
    ane_tile_handle_t *h,
    NSString *milText,
    NSData *weightBlob,
    int32_t num_anes,
    NSError **outErr
) {
    @try {
        Class clsDesc = objc_getClass("_ANEInMemoryModelDescriptor");
        Class clsModel = objc_getClass("_ANEInMemoryModel");
        Class clsSurfObj = objc_getClass("_ANEIOSurfaceObject");
        Class clsReq = objc_getClass("_ANERequest");
        if (!clsDesc || !clsModel || !clsSurfObj || !clsReq) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"ANEBridge" code:-1 userInfo:@{NSLocalizedDescriptionKey : @"Missing ANE classes"}];
            }
            return NO;
        }

        SEL selDesc = sel_registerName("modelWithMILText:weights:optionsPlist:");
        SEL selInMem = sel_registerName("inMemoryModelWithDescriptor:");
        SEL selHex = sel_registerName("hexStringIdentifier");
        SEL selCompile = sel_registerName("compileWithQoS:options:error:");
        SEL selLoad = sel_registerName("loadWithQoS:options:error:");
        SEL selSurf = sel_registerName("objectWithIOSurface:");
        SEL selReq = sel_registerName("requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:");
        if (![clsDesc respondsToSelector:selDesc] || ![clsModel respondsToSelector:selInMem] ||
            ![clsSurfObj respondsToSelector:selSurf] || ![clsReq respondsToSelector:selReq]) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"ANEBridge" code:-1 userInfo:@{NSLocalizedDescriptionKey : @"Unsupported ANE selector ABI"}];
            }
            return NO;
        }

        NSData *milData = [milText dataUsingEncoding:NSUTF8StringEncoding];
        if (!milData || !weightBlob) return NO;
        NSDictionary *weightsDict = @{
            @"@model_path/weights/weight.bin" : @{@"offset" : @(0), @"data" : weightBlob}
        };

        id desc = ((id (*)(id, SEL, id, id, id))objc_msgSend)(clsDesc, selDesc, milData, weightsDict, nil);
        if (!desc) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"ANEBridge" code:-2 userInfo:@{NSLocalizedDescriptionKey : @"Descriptor returned nil"}];
            }
            return NO;
        }

        id model = ((id (*)(id, SEL, id))objc_msgSend)(clsModel, selInMem, desc);
        if (!model || ![model respondsToSelector:selHex] || ![model respondsToSelector:selCompile] ||
            ![model respondsToSelector:selLoad]) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"ANEBridge" code:-3 userInfo:@{NSLocalizedDescriptionKey : @"inMemoryModel invalid"}];
            }
            return NO;
        }
        h->cf_model = CFBridgingRetain(model);

        NSString *hexId = ((id (*)(id, SEL))objc_msgSend)(model, selHex);
        if (!hexId || [hexId length] == 0) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"ANEBridge" code:-6 userInfo:@{NSLocalizedDescriptionKey : @"Empty hexStringIdentifier"}];
            }
            return NO;
        }

        NSDictionary *loadOpts = @{};
        if (num_anes > 1 && h->die_hint >= 0 && g_ane_fw_handle != NULL) {
            CFStringRef *hintKeyPtr = (CFStringRef *)dlsym(g_ane_fw_handle, "kANEFAneInstanceHint");
            NSString *hintKey = (hintKeyPtr && *hintKeyPtr) ? (__bridge NSString *)(*hintKeyPtr) : @"kANEFAneInstanceHint";
            loadOpts = @{hintKey : @(h->die_hint % num_anes)};
        }

        NSString *tmpDir = [NSTemporaryDirectory() stringByAppendingPathComponent:hexId];
        NSString *weightsDir = [tmpDir stringByAppendingPathComponent:@"weights"];
        NSFileManager *fm = [NSFileManager defaultManager];

        // Serialize per-hexId staging + compile + load + staging-file removal across threads and processes
        pthread_mutex_lock(&g_stage_mutex);
        int lock_fd = acquire_hex_flock(hexId);
        NSError *err = nil;
        BOOL okStageCompileLoad = YES;
        do {
            if (![fm createDirectoryAtPath:weightsDir withIntermediateDirectories:YES attributes:nil error:&err]) {
                okStageCompileLoad = NO;
                break;
            }
            if (![milData writeToFile:[tmpDir stringByAppendingPathComponent:@"model.mil"] options:NSDataWritingAtomic error:&err]) {
                okStageCompileLoad = NO;
                break;
            }
            if (![weightBlob writeToFile:[weightsDir stringByAppendingPathComponent:@"weight.bin"] options:NSDataWritingAtomic error:&err]) {
                okStageCompileLoad = NO;
                break;
            }
            atomic_fetch_add(&g_compile_count, 1);
            if (!((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                    model, selCompile, ANE_QOS_DEFAULT, @{}, &err)) {
                okStageCompileLoad = NO;
                break;
            }
            err = nil;
            BOOL okLoad = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                model, selLoad, ANE_QOS_DEFAULT, loadOpts, &err
            );
            if (!okLoad && [loadOpts count] > 0) {
                err = nil;
                okLoad = ((BOOL (*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
                    model, selLoad, ANE_QOS_DEFAULT, @{}, &err
                );
            }
            if (!okLoad) {
                okStageCompileLoad = NO;
                break;
            }
        } while (0);

        // Once loaded into ANE driver memory, immediately remove staged weight.bin & model.mil from disk
        // so multi-GB vocabulary heads never linger in /var/folders or leak on SIGKILL!
        if (tmpDir && [tmpDir length] > 8) {
            [fm removeItemAtPath:tmpDir error:nil];
        }
        release_hex_flock(lock_fd);
        pthread_mutex_unlock(&g_stage_mutex);

        if (!okStageCompileLoad) {
            if (outErr) *outErr = err;
            return NO;
        }

        h->in_surf = create_fp16_surface(h->c_in, ANE_S_TILE);
        h->out_surf = create_fp16_surface(h->c_out, ANE_S_TILE);
        if (!h->in_surf || !h->out_surf) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"ANEBridge" code:-4 userInfo:@{NSLocalizedDescriptionKey : @"IOSurfaceCreate failed"}];
            }
            return NO;
        }

        id inObj = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)(clsSurfObj, selSurf, h->in_surf);
        id outObj = ((id (*)(id, SEL, IOSurfaceRef))objc_msgSend)(clsSurfObj, selSurf, h->out_surf);
        if (!inObj || !outObj) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"ANEBridge" code:-5 userInfo:@{NSLocalizedDescriptionKey : @"ANEIOSurfaceObject returned nil"}];
            }
            return NO;
        }

        id req = ((id (*)(id, SEL, id, id, id, id, id, id, id))objc_msgSend)(
            clsReq, selReq, @[inObj], @[@(0)], @[outObj], @[@(0)], nil, nil, @(0)
        );
        if (!req) {
            if (outErr) {
                *outErr = [NSError errorWithDomain:@"ANEBridge" code:-5 userInfo:@{NSLocalizedDescriptionKey : @"ANERequest creation failed"}];
            }
            return NO;
        }

        h->cf_request = CFBridgingRetain(req);

        SEL selMap = sel_registerName("mapIOSurfacesWithRequest:cacheInference:error:");
        if ([model respondsToSelector:selMap]) {
            NSError *mapErr = nil;
            BOOL okMap = ((BOOL (*)(id, SEL, id, BOOL, NSError **))objc_msgSend)(model, selMap, req, YES, &mapErr);
            if (!okMap) {
                if (outErr) *outErr = mapErr;
                return NO;
            }
            h->surfaces_mapped = 1;
        }
        return YES;
    } @catch (NSException *ex) {
        if (outErr) {
            NSString *reason = [ex reason] ?: @"Objective-C exception in ANE compile/load";
            *outErr = [NSError errorWithDomain:@"ANEBridge" code:-99 userInfo:@{NSLocalizedDescriptionKey : reason}];
        }
        return NO;
    }
}

ane_tile_handle_t *ane_tile_create(
    const float *w_f32,
    int32_t c_out,
    int32_t c_in,
    int32_t mode,
    int32_t die_hint,
    int32_t max_compiles,
    int32_t force_amx
) {
    if (!w_f32 || c_out <= 0 || c_in <= 0) return NULL;
    size_t elems = (size_t)c_out * (size_t)c_in;
    for (size_t i = 0; i < elems; i++) {
        if (!isfinite(w_f32[i])) return NULL;
    }

    ane_tile_handle_t *h = (ane_tile_handle_t *)calloc(1, sizeof(ane_tile_handle_t));
    if (!h) return NULL;
    h->c_in = c_in;
    h->c_out = c_out;
    h->mode = (mode == ANE_MODE_W8) ? ANE_MODE_W8 : ANE_MODE_FP16;
    h->die_hint = die_hint;

    double max_row_l2 = 0.0;
    for (int32_t r = 0; r < c_out; r++) {
        const float *row = w_f32 + (size_t)r * (size_t)c_in;
        double sum_sq = 0.0;
        for (int32_t c = 0; c < c_in; c++) {
            double v = (double)row[c];
            sum_sq += v * v;
        }
        double l2 = sqrt(sum_sq);
        if (l2 > max_row_l2) max_row_l2 = l2;
    }
    double s_tile = max_row_l2 / 16.0;
    if (s_tile < 1e-7) {
        s_tile = exp2(-23.0);
    } else {
        s_tile = exp2(ceil(log2(s_tile)));
    }
    h->weight_scale = s_tile;

    h->w_eff_f32 = (float *)malloc(elems * sizeof(float));
    if (!h->w_eff_f32) {
        free(h);
        return NULL;
    }

    ane_device_info_t info;
    ane_query_device_info(&info);

    @autoreleasepool {
        NSData *blob = nil;
        NSString *mil = nil;
        if (h->mode == ANE_MODE_W8) {
            uint64_t hq = 0, hs = 0, hz = 0;
            blob = build_w8_weight_blob(w_f32, c_out, c_in, s_tile, h->w_eff_f32, &hq, &hs, &hz);
            mil = build_w8_conv_mil(c_in, c_out, ANE_S_TILE, hq, hs, hz);
        } else {
            blob = build_fp16_weight_blob(w_f32, c_out, c_in, s_tile, h->w_eff_f32);
            mil = build_fp16_conv_mil(c_in, c_out, ANE_S_TILE);
        }

        BOOL canTryHW = (!force_amx) && (info.has_ane != 0) &&
                        (max_compiles <= 0 || atomic_load(&g_compile_count) < max_compiles);
        if (canTryHW && blob && mil) {
            NSError *err = nil;
            if (try_compile_and_load_hw(h, mil, blob, info.num_anes, &err)) {
                h->backend = ANE_BACKEND_HW;
                return h;
            }
            cleanup_hw_model(h);
            if (err) {
                copy_nsstring([err localizedDescription], h->last_error, sizeof(h->last_error));
            }
            // Retry as FP16 into a temporary effective buffer so a failed retry never corrupts W8 w_eff_f32
            if (h->mode == ANE_MODE_W8 && (elems * sizeof(uint16_t) <= (24ULL << 20)) &&
                (max_compiles <= 0 || atomic_load(&g_compile_count) < max_compiles)) {
                float *retry_eff = (float *)malloc(elems * sizeof(float));
                if (retry_eff) {
                    NSData *fp16Blob = build_fp16_weight_blob(w_f32, c_out, c_in, s_tile, retry_eff);
                    NSString *fp16Mil = build_fp16_conv_mil(c_in, c_out, ANE_S_TILE);
                    NSError *err2 = nil;
                    if (fp16Blob && fp16Mil && try_compile_and_load_hw(h, fp16Mil, fp16Blob, info.num_anes, &err2)) {
                        free(h->w_eff_f32);
                        h->w_eff_f32 = retry_eff;
                        h->mode = ANE_MODE_FP16;
                        h->backend = ANE_BACKEND_HW;
                        return h;
                    }
                    free(retry_eff);
                    cleanup_hw_model(h);
                    if (err2) {
                        copy_nsstring([err2 localizedDescription], h->last_error, sizeof(h->last_error));
                    }
                }
            }
        }
    }

    h->backend = ANE_BACKEND_AMX;
    return h;
}

int32_t ane_tile_backend(const ane_tile_handle_t *h) {
    return h ? h->backend : ANE_BACKEND_NONE;
}

const char *ane_tile_last_error(const ane_tile_handle_t *h) {
    return h ? h->last_error : "null handle";
}

int32_t ane_tile_get_effective_row(const ane_tile_handle_t *h, int32_t row_idx, float *out_row_f32) {
    if (!h || !h->w_eff_f32 || !out_row_f32) return -1;
    if (row_idx < 0 || row_idx >= h->c_out) return -2;
    memcpy(
        out_row_f32,
        h->w_eff_f32 + (size_t)row_idx * (size_t)h->c_in,
        (size_t)h->c_in * sizeof(float)
    );
    return 0;
}

int32_t ane_tile_get_effective_matrix(const ane_tile_handle_t *h, float *out_mat_f32) {
    if (!h || !h->w_eff_f32 || !out_mat_f32) return -1;
    size_t elems = (size_t)h->c_out * (size_t)h->c_in;
    memcpy(out_mat_f32, h->w_eff_f32, elems * sizeof(float));
    return 0;
}

static void eval_amx_chunk(
    const ane_tile_handle_t *h,
    const float *x_f32,
    float *y_f32,
    int32_t n_rows,
    double extra_scale
) {
    cblas_sgemm(
        CblasRowMajor,
        CblasNoTrans,
        CblasTrans,
        n_rows,
        h->c_out,
        h->c_in,
        (float)extra_scale,
        x_f32,
        h->c_in,
        h->w_eff_f32,
        h->c_in,
        0.0f,
        y_f32,
        h->c_out
    );
}

int32_t ane_tile_eval(
    ane_tile_handle_t *h,
    const float *x_f32,
    float *y_f32,
    int32_t n_rows,
    double extra_scale
) {
    if (!h || !x_f32 || !y_f32 || n_rows <= 0 || n_rows > (INT32_MAX - ANE_S_TILE)) return -1;
    if (!isfinite(extra_scale) || fabs(extra_scale) > (double)FLT_MAX) return -1;
    for (size_t i = 0, n = (size_t)n_rows * (size_t)h->c_in; i < n; i++) {
        if (!isfinite(x_f32[i])) return -2;
    }

    if (h->backend != ANE_BACKEND_HW || !h->cf_model || !h->cf_request || !h->in_surf || !h->out_surf) {
        eval_amx_chunk(h, x_f32, y_f32, n_rows, extra_scale);
        return ANE_BACKEND_AMX;
    }

    int32_t c_in = h->c_in;
    int32_t c_out = h->c_out;
    double s_tile = h->weight_scale;
    double betas[ANE_S_TILE];

    size_t in_stride_elems = IOSurfaceGetBytesPerRow(h->in_surf) / sizeof(uint16_t);
    size_t out_stride_elems = IOSurfaceGetBytesPerRow(h->out_surf) / sizeof(uint16_t);
    if (in_stride_elems < ANE_S_TILE || out_stride_elems < ANE_S_TILE) {
        eval_amx_chunk(h, x_f32, y_f32, n_rows, extra_scale);
        return ANE_BACKEND_AMX;
    }

    @autoreleasepool {
        @try {
            id model = (__bridge id)h->cf_model;
            id req = (__bridge id)h->cf_request;
            SEL selEval = sel_registerName("evaluateWithQoS:options:request:error:");
            if (![model respondsToSelector:selEval]) {
                cleanup_hw_model(h);
                h->backend = ANE_BACKEND_AMX;
                eval_amx_chunk(h, x_f32, y_f32, n_rows, extra_scale);
                return ANE_BACKEND_AMX;
            }

            for (int32_t base = 0; base < n_rows; base += ANE_S_TILE) {
                int32_t chunk_n = n_rows - base;
                if (chunk_n > ANE_S_TILE) chunk_n = ANE_S_TILE;

                for (int32_t t = 0; t < chunk_n; t++) {
                    const float *xr = x_f32 + (size_t)(base + t) * (size_t)c_in;
                    double sum_sq = 0.0;
                    double amax = 0.0;
                    for (int32_t c = 0; c < c_in; c++) {
                        double v = (double)xr[c];
                        sum_sq += v * v;
                        double av = fabs(v);
                        if (av > amax) amax = av;
                    }
                    if (amax == 0.0) {
                        betas[t] = 0.0;
                    } else {
                        double b1 = sqrt(sum_sq) / 16.0;
                        double b2 = amax / 16.0;
                        double b = (b1 > b2) ? b1 : b2;
                        if (b < 1e-12) b = 1e-12;
                        betas[t] = b;
                    }
                }
                for (int32_t t = chunk_n; t < ANE_S_TILE; t++) {
                    betas[t] = 0.0;
                }

                if (IOSurfaceLock(h->in_surf, 0, NULL) != kIOReturnSuccess) {
                    eval_amx_chunk(h, x_f32 + (size_t)base * (size_t)c_in, y_f32 + (size_t)base * (size_t)c_out, chunk_n, extra_scale);
                    continue;
                }
                _Float16 *in_base = (_Float16 *)IOSurfaceGetBaseAddress(h->in_surf);
                double inv_betas[ANE_S_TILE];
                for (int32_t t = 0; t < chunk_n; t++) {
                    inv_betas[t] = (betas[t] > 0.0) ? (1.0 / betas[t]) : 0.0;
                }
                for (int32_t c = 0; c < c_in; c++) {
                    _Float16 *dst_row = in_base + (size_t)c * in_stride_elems;
                    for (int32_t t = 0; t < chunk_n; t++) {
                        double v = (double)x_f32[(size_t)(base + t) * (size_t)c_in + (size_t)c] * inv_betas[t];
                        dst_row[t] = (_Float16)v;
                    }
                    for (int32_t t = chunk_n; t < ANE_S_TILE; t++) {
                        dst_row[t] = (_Float16)0.0f;
                    }
                }
                IOSurfaceUnlock(h->in_surf, 0, NULL);

                NSError *err = nil;
                BOOL ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                    model, selEval, ANE_QOS_DEFAULT, @{}, req, &err
                );
                if (!ok) {
                    usleep(1000);
                    err = nil;
                    ok = ((BOOL (*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                        model, selEval, ANE_QOS_DEFAULT, @{}, req, &err
                    );
                }
                if (!ok) {
                    if (err) copy_nsstring([err localizedDescription], h->last_error, sizeof(h->last_error));
                    cleanup_hw_model(h);
                    h->backend = ANE_BACKEND_AMX;
                    eval_amx_chunk(
                        h,
                        x_f32 + (size_t)base * (size_t)c_in,
                        y_f32 + (size_t)base * (size_t)c_out,
                        n_rows - base,
                        extra_scale
                    );
                    return ANE_BACKEND_AMX;
                }

                if (IOSurfaceLock(h->out_surf, kIOSurfaceLockReadOnly, NULL) != kIOReturnSuccess) {
                    eval_amx_chunk(h, x_f32 + (size_t)base * (size_t)c_in, y_f32 + (size_t)base * (size_t)c_out, chunk_n, extra_scale);
                    continue;
                }
                const _Float16 *out_base = (const _Float16 *)IOSurfaceGetBaseAddress(h->out_surf);
                double post_scales[ANE_S_TILE];
                for (int32_t t = 0; t < chunk_n; t++) {
                    post_scales[t] = betas[t] * s_tile * extra_scale;
                }
                for (int32_t t = 0; t < chunk_n; t++) {
                    float *yr = y_f32 + (size_t)(base + t) * (size_t)c_out;
                    double ps = post_scales[t];
                    if (ps == 0.0) {
                        memset(yr, 0, (size_t)c_out * sizeof(float));
                        continue;
                    }
                    for (int32_t c = 0; c < c_out; c++) {
                        yr[c] = (float)((double)out_base[(size_t)c * out_stride_elems + (size_t)t] * ps);
                    }
                }
                IOSurfaceUnlock(h->out_surf, kIOSurfaceLockReadOnly, NULL);
            }
        } @catch (NSException *ex) {
            copy_nsstring([ex reason] ?: @"Objective-C exception in ANE eval", h->last_error, sizeof(h->last_error));
            cleanup_hw_model(h);
            h->backend = ANE_BACKEND_AMX;
            eval_amx_chunk(h, x_f32, y_f32, n_rows, extra_scale);
            return ANE_BACKEND_AMX;
        }
    }
    return ANE_BACKEND_HW;
}

void ane_tile_destroy(ane_tile_handle_t *h) {
    if (!h) return;
    cleanup_hw_model(h);
    if (h->w_eff_f32) {
        free(h->w_eff_f32);
        h->w_eff_f32 = NULL;
    }
    free(h);
}
