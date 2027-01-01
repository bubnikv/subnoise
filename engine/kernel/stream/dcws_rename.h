/* SPDX-License-Identifier: MIT (engine/kernel/stream/LICENSE) */
/* Renames dcws.c's public functions to DCWS_VARIANT<name> (x86 runtime dispatch: dcws_dispatch.c), and keeps them
 * out of the library's exported symbols (only the dispatcher's dcws_* are exported). Used with -include. */
#define DCWS_CAT2(a, b) a##b
#define DCWS_CAT(a, b) DCWS_CAT2(a, b)
#define dcws_release_workspace DCWS_CAT(DCWS_VARIANT, release_workspace)
#define dcws_free DCWS_CAT(DCWS_VARIANT, free)
#define dcws_load DCWS_CAT(DCWS_VARIANT, load)
#define dcws_info DCWS_CAT(DCWS_VARIANT, info)
#define dcws_state_bytes DCWS_CAT(DCWS_VARIANT, state_bytes)
#define dcws_open DCWS_CAT(DCWS_VARIANT, open)
#define dcws_close DCWS_CAT(DCWS_VARIANT, close)
#define dcws_out_capacity DCWS_CAT(DCWS_VARIANT, out_capacity)
#define dcws_flush_capacity DCWS_CAT(DCWS_VARIANT, flush_capacity)
#define dcws_push_multi DCWS_CAT(DCWS_VARIANT, push_multi)
#define dcws_flush_multi DCWS_CAT(DCWS_VARIANT, flush_multi)
#define dcws_push_multi_aux DCWS_CAT(DCWS_VARIANT, push_multi_aux)
#define dcws_flush_multi_aux DCWS_CAT(DCWS_VARIANT, flush_multi_aux)
#define dcws_push DCWS_CAT(DCWS_VARIANT, push)
#define dcws_flush DCWS_CAT(DCWS_VARIANT, flush)
#define dcws_set_int8 DCWS_CAT(DCWS_VARIANT, set_int8)
#define dcws_int8_fast DCWS_CAT(DCWS_VARIANT, int8_fast)
#define dcws_set_attn8 DCWS_CAT(DCWS_VARIANT, set_attn8)
#define DCWS_API __attribute__((visibility("hidden")))
