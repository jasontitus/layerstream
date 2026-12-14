# Comparing training data

Experiments in Studio answers a narrow question. How does changing these examples affect predictions on the same held-out questions after the same number of updates?

## Try one edit

1. In **Data**, save a supervised collection with independent train, validation and test groups. Put your questions and expected answers in the validation split. Save another version with one training answer corrected. Keep the test set for a final check.
2. Select a finished standard LoRA SFT run in Studio, then open **Experiments**. The selected run supplies the local model, tokenizer, fixed boundary, cache and starting settings. Refresh after switching templates.
3. Select both versions, choose **Each version separately** and use the original version for the fixed question bank. Choose **Prioritize changed rows** and a small update count. Start with one seed and leave early stopping off.
4. For a supported MLX model such as Qwen4 or Inkling 2 Mini, enable **Compare generated answers after each trial** to see the actual text for each question. Choose **Preview experiment**. Check the proposed updates, draws, distinct rows and cache inventory. If needed, **Build missing cache** starts one local cache-only job over the union of the selected draws and validation rows. Wait for it to finish, then preview again. Preview itself never starts a training or cache job.
5. Choose **Queue trials** and confirm the workers. Open a trial for its live memory history, loss and question traces. Check **Rows used** once it finishes to see the planned and actual exposures for each distinct sequence.
6. Compare the paired loss changes in experiment history. Negative changes mean the expected answers became more likely. Repeat with several seeds and **Cover every example** before choosing a version. Reserve fresh, unseen tests for your final decision.

## Reading the results

Loss is token-weighted negative log likelihood on the selected validation questions. The impact table subtracts the control’s loss from the candidate’s loss. It pairs only completed runs with the same question bank identifier, final update, seed, rank and learning rate. Each question also has an individual loss change. **Exact** requires every supervised token to be the highest-scoring token when given the preceding reference tokens. Use **Generated answers** to read each trial’s output side by side. The [evaluation guide](generation-cache.md) covers checkpoint comparisons and cache timing.

The bank is the first requested validation rows of one selected collection, capped at 32. All trials reuse that bank. A source, prompt or token sequence crossing split boundaries blocks the plan. Distinct answers to the same prompt require separate versions. Check for semantic duplicates manually. Reusing a bank to choose edits can overfit it. Small samples and different worker hardware can move scores even without a useful improvement.

## Choosing the training rows

- **One weighted mix** allocates updates proportional to positive integer weights. A weight of 3 paired with a weight of 1 gives six and two draws in an eight-step trial. Largest remainders round fractional allocations. Increase steps if rounding would exclude a selected collection.
- **Each version separately** gives every version the same number of steps. The bank’s version is the control. Prioritizing changes selects training sequences outside the intersection of all versions first, then fills spare slots from shared sequences. The trainer shuffles the selected rows. A row removed from one version can only be drawn from versions where it exists.
- **Leave out each collection in turn** compares the complete mix to each reduced mix, reallocating its steps among the remaining collections. Rows shared across collections can still appear. This estimates the effect of changing the mix at a fixed update budget.
- **Representative sample** takes a deterministic seed-based sample within each collection. Every unique sequence is drawn once before repeating. **Cover every example** raises the update count until all selected sequences fit in every variant, including the least-weighted collection. Short collections can repeat, and shared rows count toward both collections. The preview shows unique counts separately. Full coverage disables early stopping.

## Limits and placement

Each trial starts a fresh adapter with one example per optimizer update. The template supplies the model and optimizer settings. Experiments clear warm starts, phone sharing, external tracking, custom evaluators and shard purging. The worker replans how many suffix layers to pin. Rank changes preserve the adapter's alpha-to-rank ratio. A sweep takes the Cartesian product of learning rates, ranks, seeds and data variants. At most 12 versions, 64 trials, 10,000 steps per trial and 64 MiB of serialized draw data are accepted. The default budget of 256 updates covers all planned trials together. It excludes validation, cache production and explicitly authorized retries. A positive patience stops an eligible run after that many consecutive validation checks without improvement.

Use one Studio coordinator per workspace. Local execution is the default. To distribute independent trials, select trusted registered workers and increase concurrency. Each worker needs the same absolute model and workspace paths, including the experiment files, and access to the same cache rows or a matching replica. The coordinator considers idle hosts, available accelerator memory, backend compatibility, the template's memory limits and estimated peak usage. It prefers workers that completed a trial in this experiment. Workers handling a previous trial can reuse a compatible resident session when configured for it. The queue waits when none qualify. Preview counts indexed entries. Strict replay checks cache binding and verifies row checksums at runtime. Independent trials do not synchronize gradients.

Pause and cancel affect only pending dispatches. Stop active jobs from their run pages. Restarting Studio requires **Resume queue** for pending trials. Retry creates a fresh run after a failure or interruption, checks for existing worker ownership and resumes pending work. Review a stale worker assignment before retrying. Keep the controller and its shared filesystem private. Experiment plans, selections, version IDs, row keys and question text live under `runs/.experiments/`. Individual runs retain ordinary configuration, events, checkpoints and question traces.

This workflow needs an existing boundary cache and local tokenizer. It covers standard supervised LoRA replay. Preference training, looped objectives, full-suffix training and the separate DeepSeek STQ 1.75 path use other training flows.

## Choosing the next configuration

Open a finished experiment in **Experiment history**, expand **What should I train next?**, set the additional update budget and select **Suggest next experiment**. This reads existing results. Use **Preview recommended experiment** to inspect the new draws, cache inventory and workers. Queue trials only after reviewing the preview. A new seed may select uncached examples. Building those rows requires a separate confirmation and a second preview before training.

The suggestion compares a control with one alternative, varying either the learning rate or the LoRA rank. The same fresh seeds are used for both. Every data variant is retained, so the minimum budget is twice the number of variants times the update count per trial. For example, two dataset versions at four updates each need at least 16 additional updates for one paired seed. Studio proposes at most three paired seeds at a time, subject to the budget and trial limit. The source's worker choices carry over and early stopping is disabled. Each follow-up records the source experiment ID. Use its own history entry for the next recommendation.

### What counts as evidence

- The first complete parameter setting in the selected experiment supplies the reference. Studio considers the selected experiment and up to 100 recently modified experiment plans with matching template settings, collection order and weights, sampling mode, comparison, training length and validation data. The selected experiment has priority for duplicate seeds.
- A usable observation finishes the entire schedule, records the expected exposures and distinct row count, and evaluates every question at the final update. Failed, interrupted and early-stopped trials are excluded. A missing data variant excludes that setting for that seed.
- Each seed's score is the mean final validation loss across data variants, weighted equally. Comparisons require the same validation bank ID, seed and draw file digests. Only settings differing in one parameter enter the comparison. Test scores and generated answers play no role.
- The evidence table reports candidate loss minus reference loss and the standard error of the paired differences. A single pair cannot estimate the standard error. After three or more shared seeds, an improvement larger than twice its standard error advances the candidate. Among qualifying candidates the largest mean improvement wins. A clear regression retains the reference. An uncertain result prompts more pairs up to six, then the reference is retained.
- When no repeat is needed, Studio tries an untested neighbor in order of half the rate, double the rate, half the rank, then a geometric midpoint toward a previously attempted rate. This local search keeps ranks at or below the current leader's rank for new probes. A measured higher rank can become the leader from earlier sweeps.

These thresholds guide the next experiment. Repeated selection on the same validation bank makes the displayed uncertainty unsuitable as a final statistical guarantee. Verify the chosen configuration on a separate untouched test set.
