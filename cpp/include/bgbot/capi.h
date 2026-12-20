// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Mark Higgins (engine), Customation AS (C API)
//
// bgsage_capi — a flat C ABI over the bgbot engine core, for embedders
// that cannot (or should not) use the Python package: engine daemons,
// FFI bindings, GUIs. One bgsage_engine handle corresponds to one
// evaluation level; handles are cheap to keep and reuse, expensive to
// create (the model loads from disk).
//
// The engine underneath is the production one: the Stage 13 direct cubeful
// engine (DirectCubefulEngine, one .dcfn model file, no bearoff database).
// Every call here is the same C++ call the Python analyzer makes for that
// level — see capi.cpp for the line-by-line references.
//
// Thread-safety: calls on ONE handle must be serialized by the caller.
// bgsage_engine_cancel is the exception: it may be called from any thread
// while an evaluation runs on the handle. Different handles may be used
// from different threads concurrently.
#ifndef BGBOT_CAPI_H
#define BGBOT_CAPI_H

#include <stddef.h>

#ifdef _WIN32
#  ifdef BGSAGE_CAPI_BUILD
#    define BGSAGE_API __declspec(dllexport)
#  else
#    define BGSAGE_API __declspec(dllimport)
#  endif
#else
#  define BGSAGE_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ── Errors ──────────────────────────────────────────────────────────
// Every fallible function returns 0 on success, nonzero on failure and,
// when err/errlen are supplied, writes a NUL-terminated message.
#define BGSAGE_OK              0
#define BGSAGE_E_INVALID_ARG   1
#define BGSAGE_E_LOAD_FAILED   2
#define BGSAGE_E_EVAL_FAILED   3
#define BGSAGE_E_CANCELLED     4
#define BGSAGE_E_BUFFER_SMALL  5

// ── Board convention ────────────────────────────────────────────────
// int[26], always from the perspective of the player on roll:
// index 0 = opponent's bar (>= 0), 1..24 = points (positive = player on
// roll), 25 = the on-roll player's bar (>= 0).
#define BGSAGE_BOARD_SIZE 26

// ── Engine construction ─────────────────────────────────────────────

typedef struct bgsage_engine bgsage_engine;

#define BGSAGE_KIND_PLY     1  // n_plies 1..4; 1 = raw network (XG convention)
#define BGSAGE_KIND_ROLLOUT 2  // rollout per bgsage_rollout_config

// Rollout levels — the engine's own level codes. 1T, 2T and 3T are fixed
// recipes the engine owns; only the full rollout is configurable.
//   1T: 72 trials,  truncation depth 5, 1-ply decisions
//   2T: 360 trials, truncation depth 7, 2-ply decisions; checker play drops
//       to 1-ply past late threshold 1, the cube stays 2-ply
//   3T: 360 trials, truncation depth 7, 3-ply decisions; both drop to 2-ply
//       past late threshold 2
// (DirectCubefulEngine::evaluate_cube_rollout holds the authoritative table.)
#define BGSAGE_ROLLOUT_FULL 0
#define BGSAGE_ROLLOUT_1T   1
#define BGSAGE_ROLLOUT_2T   2
#define BGSAGE_ROLLOUT_3T   3

// "Follow the engine's rule for this setting" in the ply fields below.
#define BGSAGE_ROLLOUT_INHERIT (-1)

// Rollout configuration. For 1T-3T only `level` and `seed` are read; the
// remaining fields configure BGSAGE_ROLLOUT_FULL and mirror the Python
// analyzer's full-rollout arguments.
typedef struct {
    int level;              // BGSAGE_ROLLOUT_*
    int n_trials;           // default 1296
    int truncation_depth;   // default 0 = play every trial to completion
    int decision_ply;       // default 1
    int truncation_ply;     // default INHERIT = decision_ply
    int late_ply;           // default INHERIT = decision_ply
    int late_threshold;     // default 20: moves before late_ply takes over
    int cube_ply;           // default INHERIT = decision_ply
    int cube_late_ply;      // default INHERIT = cube_ply when set, else late_ply
    unsigned int seed;      // default 42
} bgsage_rollout_config;

// Fill a config with the full-rollout defaults above.
BGSAGE_API void bgsage_rollout_config_init(bgsage_rollout_config* config);

// What a rollout level resolves to inside the engine, every field concrete
// (no INHERIT), for callers that describe a level to a user. For
// BGSAGE_ROLLOUT_FULL this is the default full rollout. The returned config
// is descriptive: passing it to bgsage_engine_create is the same as passing
// just its `level` for 1T-3T.
BGSAGE_API int bgsage_rollout_level_params(int level, bgsage_rollout_config* out);

typedef struct {
    // The Stage 13 model file (sl_s13_cubeful.dcfn).
    const char* model_path;

    int kind;                       // BGSAGE_KIND_*
    int n_plies;                    // KIND_PLY: 1..4
    bgsage_rollout_config rollout;  // KIND_ROLLOUT
    int filter_max_moves;           // move filter (default 5 when 0)
    double filter_threshold;        // default 0.08 when 0
    int threads;                    // parallel threads; 0 = one per logical CPU
} bgsage_engine_config;

BGSAGE_API bgsage_engine* bgsage_engine_create(
    const bgsage_engine_config* config, char* err, size_t errlen);
BGSAGE_API void bgsage_engine_destroy(bgsage_engine* engine);

// ── Per-call cube/match context ─────────────────────────────────────

#define BGSAGE_OWNER_CENTERED 0
#define BGSAGE_OWNER_MOVER    1
#define BGSAGE_OWNER_OPPONENT 2

typedef struct {
    int cube_value;   // 1, 2, 4, ...
    int owner;        // BGSAGE_OWNER_*
    int away1;        // mover's away score; 0/0 = money game
    int away2;
    int is_crawford;
    int jacoby;       // money only; forced off in match play internally
    int beaver;       // money only; forced off in match play internally
} bgsage_cube_ctx;

// ── Results ─────────────────────────────────────────────────────────
// Stage 13 values cubeful equity directly; the five probabilities and the
// cubeless equity come from the model's cubeless head. Engine creation
// fails for a model without that head, so every successful result carries
// them.

typedef struct {
    double win, win_gammon, win_backgammon, lose_gammon, lose_backgammon;
} bgsage_probs;

typedef struct {
    bgsage_probs probs;   // from the perspective named by the function
    double cubeless;      // score-aware in match play
    double cubeful;       // with the side to act taking its best cube action
} bgsage_eval;

typedef struct {
    bgsage_probs probs;   // pre-roll, mover's perspective
    double cubeless;
    double equity_nd, equity_dt, equity_dp;  // offerer's POV, normalized
    double optimal_equity;                   // equity of the best action
    int should_double, should_take, is_beaver;
} bgsage_cube_result;

typedef struct {
    int board[BGSAGE_BOARD_SIZE];  // post-move board, mover's perspective
    bgsage_probs probs;            // post-move, mover's perspective
    double cubeless;
    double cubeful;                // ranking equity (cubeful)
    double equity_diff;            // 0 for best, negative below
} bgsage_move;

// ── Evaluation ──────────────────────────────────────────────────────

// Evaluation of a post-move board (mover just moved; opponent on roll
// next and free to use the cube), from the mover's perspective.
BGSAGE_API int bgsage_post_move(
    bgsage_engine* engine, const int board[BGSAGE_BOARD_SIZE],
    const bgsage_cube_ctx* cube, bgsage_eval* out, char* err, size_t errlen);

// Pre-roll evaluation of a position from the on-roll player's
// perspective (the chance node before the mover rolls): flip, evaluate
// post-move, invert — the identity used across the platform.
BGSAGE_API int bgsage_pre_roll(
    bgsage_engine* engine, const int board[BGSAGE_BOARD_SIZE],
    const bgsage_cube_ctx* cube, bgsage_eval* out, char* err, size_t errlen);

// Cube action for the player on roll.
BGSAGE_API int bgsage_cube_action(
    bgsage_engine* engine, const int board[BGSAGE_BOARD_SIZE],
    const bgsage_cube_ctx* cube, bgsage_cube_result* out,
    char* err, size_t errlen);

// Ranked checker plays for the given dice, best first; *n_out receives the
// count. The list is never cut short: when it does not fit in max_moves
// entries the call fails with BGSAGE_E_BUFFER_SMALL and the message names
// the size needed.
BGSAGE_API int bgsage_checker_play(
    bgsage_engine* engine, const int board[BGSAGE_BOARD_SIZE],
    int die1, int die2, const bgsage_cube_ctx* cube,
    bgsage_move* out, int max_moves, int* n_out, char* err, size_t errlen);

// ── Progress and cancellation ───────────────────────────────────────

// Progress is reported by rollout engines only: the callback runs on the
// rollout's worker threads, about every 1% of the trials. Cancellation is
// cooperative — a rollout stops at its next trial and the call returns
// BGSAGE_E_CANCELLED — and the flag stays set until
// bgsage_engine_reset_cancel, so reset it before starting the next call.
typedef void (*bgsage_progress_fn)(void* user, int done, int total);
BGSAGE_API void bgsage_engine_set_progress(
    bgsage_engine* engine, bgsage_progress_fn fn, void* user);
BGSAGE_API void bgsage_engine_cancel(bgsage_engine* engine);
BGSAGE_API void bgsage_engine_reset_cancel(bgsage_engine* engine);

// ── Introspection ───────────────────────────────────────────────────

// The C API's own semantic version, e.g. "0.2.0".
BGSAGE_API const char* bgsage_capi_version(void);

#ifdef __cplusplus
}  // extern "C"
#endif

#endif  // BGBOT_CAPI_H
