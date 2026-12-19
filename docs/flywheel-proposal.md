# Flywheel proposals (from the Killscreen integration)

Killscreen did not need changes to Flywheel to distill a PPO teacher into an
LLM: labeled JSONL rows, the file source, `eval.metric: command`, and the
torch backend all worked as documented. These are changes that would make this
kind of use easier. None were made; the Flywheel repo was not modified.

1. **Episode-level eval hook for sequential environments.** `eval.metric:
   command` scores one row at a time after the model server has stopped, so it
   cannot run a multi-step environment (a gameplay episode needs hundreds of
   lockstep model calls). Proposal: an optional `eval.game` block with an
   argv command that is started *while* the candidate's server is up, receives
   the endpoint URL, plays N episodes, and prints JSON metrics plus the score.
   The gate could then compare gameplay scores instead of per-row agreement.

2. **Batched generation in the gate.** The gate generates answers one request
   at a time. For a 0.6B model and a few hundred short answers this is minutes,
   not hours, but batching rows (say `eval.batch_size`) in `torch_worker`
   would cut gate time by an order of magnitude on small models.

3. **Constrained or short-answer decoding.** Action prompts expect a single
   word from a fixed set. A per-config `eval.allowed_answers` (or logit mask)
   would make the gate measure decisions instead of formatting, and would let
   the gameplay eval skip reply parsing.

4. **Per-row metadata in the scorer is already enough** for agreement scoring
   (`row.meta.teacher_action`). Documenting that `meta` round-trips through
   collect and eval unchanged would make this pattern more discoverable.

5. **Nothing needed for datasets or backends.** The `messages` row shape, the
   file source, the labeled-row pass-through in the labeler, `chat_template_kwargs:
   {enable_thinking: false}` for Qwen3, and `eval.max_tokens` all behaved as
   the code reads.
