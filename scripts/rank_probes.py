"""Check inverse indexing under periodic omissions with literal filtering."""

import random

TASKS = {
    "sector": (
        "i, k",
        "A disk has sectors 0,1,2,... . Every kth sector stores parity, starting at sector k-1. The rest store one data byte each in order. Which sector holds byte i? Byte indexing starts at zero. i>=0 and k>=2. Use constant time.",
    ),
    "packet": (
        "j, k",
        "Packets are numbered 1,2,... . Every multiple of k is a heartbeat, all others are messages. Return the packet number of the jth message. j>=1 and k>=2. Use constant time.",
    ),
    "reserved": (
        "i, k, r",
        "Array slots are numbered from zero. Slots whose index modulo k equals r are reserved. Return the slot used by item i when items 0,1,... fill free slots in order. i>=0, k>=2, 0<=r<k. Use constant time.",
    ),
    "gapBlocks": (
        "i, u, v",
        "A repeating calendar starts with u working days then v days off. Number all calendar days from 0. Return the calendar day of working day i, where the first working day has index zero. i>=0 and u,v>=1. Use constant time.",
    ),
    "secondFilter": (
        "i, a, b",
        "Start with the sequence 0,1,2,... . Remove every ath item (first removed is a-1), then remove every bth item of the survivors (first removed has survivor index b-1). What original number is now at index i, zero-based? i>=0, a,b>=2. Use constant time.",
    ),
    "rowHeaders": (
        "i, k",
        "Each row of a file has k bytes, of which the first is a header and all others are payload. Return the zero-based file offset of payload byte i, counting payload bytes from zero. i>=0 and k>=2. Use constant time.",
    ),
}


def cases(name, seed, count):
    pick = random.Random(f"{seed}-{name}").randint
    for _ in range(count):
        k = pick(2, 24)
        i = pick(0, 159)
        positions = range(2 * i + 2)
        if name == "sector":
            yield [i, k], [j for j in positions if (j + 1) % k][i]
        elif name == "packet":
            yield [i + 1, k], [j for j in range(1, 2 * i + 3) if j % k][i]
        elif name == "reserved":
            r = pick(0, k - 1)
            yield [i, k, r], [j for j in positions if j % k != r][i]
        elif name == "gapBlocks":
            u, v = pick(1, 10), pick(1, 9)
            yield [i, u, v], [j for j in range(10 * (i + 1)) if j % (u + v) < u][i]
        elif name == "secondFilter":
            b = pick(2, 24)
            first = [j for j in range(4 * (i + 1)) if (j + 1) % k]
            yield [i, k, b], [v for j, v in enumerate(first) if (j + 1) % b][i]
        elif name == "rowHeaders":
            yield [i, k], [j for j in positions if j % k][i]
        else:
            raise ValueError(name)
