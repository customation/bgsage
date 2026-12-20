// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2026 Mark Higgins (engine), Customation AS (C API)
//
// Implementation notes: every evaluation flow here is the call an existing
// reference consumer makes, with nothing added in between — the pybind
// bindings of DirectCubefulEngine (cube_action_fast, checker_play_fast,
// batch_rollout_cube, batch_rollout_checker in cpp/pybind/bindings.cpp) and
// the Python DirectCubefulAnalyzer that drives them
// (python/bgsage/direct_cubeful.py: _rollout_overrides, cube_action,
// checker_play, post_move_analytics). Divergence from those references is
// a bug; the parity harness in the engine daemon's repository compares this
// API's output against BgBotAnalyzer.

#include "bgbot/capi.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "bgbot/board.h"
#include "bgbot/cube.h"
#include "bgbot/direct_cubeful.h"
#include "bgbot/rollout.h"

using namespace bgbot;

namespace {

constexpr const char* kVersion = "0.2.0";

// Move filter defaults (the analyzer's TINY filter).
constexpr int kDefaultFilterMaxMoves = 5;
constexpr float kDefaultFilterThreshold = 0.08f;

// Full-rollout defaults (DirectCubefulAnalyzer.__init__).
constexpr int kDefaultRolloutTrials = 1296;
constexpr int kDefaultRolloutTruncation = 0;
constexpr int kDefaultRolloutDecisionPly = 1;
constexpr int kDefaultRolloutLateThreshold = 20;
constexpr unsigned int kDefaultRolloutSeed = 42;

// What the engine's rollout entry points read as "use your own rule".
constexpr int kEngineUnset = -1;
// What the engine reads as "run the level's own trial count".
constexpr int kEngineLevelTrials = 0;

constexpr int kMinPlies = 1;
constexpr int kMaxPlies = 4;

constexpr const char* kErrInvalidArgument = "invalid argument";
constexpr const char* kErrCancelled = "cancelled";
constexpr const char* kErrNoCubelessHead =
    "model has no cubeless head: it cannot report win/gammon/backgammon probabilities";
constexpr const char* kErrNoCubelessResult =
    "engine returned a result without cubeless probabilities";

void set_error(char* err, size_t errlen, const std::string& message) {
    if (err == nullptr || errlen == 0) return;
    std::snprintf(err, errlen, "%s", message.c_str());
}

CubeOwner to_owner(int owner) {
    switch (owner) {
        case BGSAGE_OWNER_MOVER: return CubeOwner::PLAYER;
        case BGSAGE_OWNER_OPPONENT: return CubeOwner::OPPONENT;
        default: return CubeOwner::CENTERED;
    }
}

int flipped_owner(int owner) {
    switch (owner) {
        case BGSAGE_OWNER_MOVER: return BGSAGE_OWNER_OPPONENT;
        case BGSAGE_OWNER_OPPONENT: return BGSAGE_OWNER_MOVER;
        default: return BGSAGE_OWNER_CENTERED;
    }
}

// The CubeInfo every direct binding builds: match play force-disables
// jacoby and beaver, the cube is uncapped (max_cube_value 0).
CubeInfo make_cube_info(const bgsage_cube_ctx& cube) {
    const bool match_play = cube.away1 > 0 || cube.away2 > 0;
    return CubeInfo{cube.cube_value, to_owner(cube.owner),
                    MatchInfo{cube.away1, cube.away2, cube.is_crawford != 0},
                    -1.0f,
                    match_play ? false : cube.jacoby != 0,
                    match_play ? false : cube.beaver != 0,
                    0};
}

Board to_board(const int values[BGSAGE_BOARD_SIZE]) {
    Board board{};
    for (int i = 0; i < BGSAGE_BOARD_SIZE; ++i) board[i] = values[i];
    return board;
}

void from_board(const Board& board, int out[BGSAGE_BOARD_SIZE]) {
    for (int i = 0; i < BGSAGE_BOARD_SIZE; ++i) out[i] = board[i];
}

bgsage_probs to_probs(const std::array<float, 5>& probs) {
    return {probs[0], probs[1], probs[2], probs[3], probs[4]};
}

// Rollout settings resolved to the arguments the engine's rollout entry
// points take — DirectCubefulAnalyzer._rollout_overrides.
struct RolloutArgs {
    int level = BGSAGE_ROLLOUT_FULL;
    int n_trials_override = kEngineLevelTrials;
    int truncation_depth = kEngineUnset;
    int decision_ply = kEngineUnset;
    int late_ply = kEngineUnset;
    int late_threshold = kEngineUnset;
    int truncation_ply = kEngineUnset;
    int cube_ply = kEngineUnset;
    int cube_late_ply = kEngineUnset;
    uint32_t seed = kDefaultRolloutSeed;
};

RolloutArgs resolve_rollout(const bgsage_rollout_config& config) {
    RolloutArgs args;
    args.level = config.level;
    args.seed = config.seed;
    if (config.level != BGSAGE_ROLLOUT_FULL) return args;  // 1T-3T: the engine's fixed recipe
    args.n_trials_override = config.n_trials;
    args.truncation_depth = config.truncation_depth;
    args.decision_ply = config.decision_ply;
    args.late_ply = config.late_ply > 0 ? config.late_ply : config.decision_ply;
    args.late_threshold = config.late_threshold;
    args.truncation_ply = config.truncation_ply > 0 ? config.truncation_ply : config.decision_ply;
    args.cube_ply = config.cube_ply > 0 ? config.cube_ply : kEngineUnset;
    args.cube_late_ply = config.cube_late_ply > 0 ? config.cube_late_ply : kEngineUnset;
    return args;
}

}  // namespace

struct bgsage_engine {
    int kind = BGSAGE_KIND_PLY;
    int n_plies = kMinPlies;
    int filter_max_moves = kDefaultFilterMaxMoves;
    float filter_threshold = kDefaultFilterThreshold;
    int threads = 1;
    RolloutArgs rollout;

    std::unique_ptr<DirectCubefulEngine> direct;

    bgsage_progress_fn progress_fn = nullptr;
    void* progress_user = nullptr;
};

namespace {

// One cube decision at the handle's level, for the side on roll at `board`.
// Ply levels: the cube_action_fast binding. Rollout levels: the
// batch_rollout_cube binding's single-position branch, including its
// "cancelled rollouts return a meaningless value" check.
DirectCubeDecision cube_decision(const bgsage_engine& engine, const Board& board,
                                 const CubeInfo& ci) {
    const DirectCubefulEngine& direct = *engine.direct;
    if (engine.kind == BGSAGE_KIND_PLY) {
        if (engine.n_plies <= 1) return direct.evaluate_cube_1ply(board, ci, true);
        return direct.analyze_cube_nply(board, ci, engine.n_plies, true, engine.threads);
    }
    const RolloutArgs& r = engine.rollout;
    DirectCubefulEngine::RolloutHooks hooks;
    if (engine.progress_fn != nullptr) {
        const bgsage_progress_fn fn = engine.progress_fn;
        void* const user = engine.progress_user;
        hooks.progress = [fn, user](int done, int total) { fn(user, done, total); };
    }
    DirectCubeDecision decision = direct.analyze_cube_rollout(
        board, ci, r.level, r.n_trials_override, r.seed, engine.threads,
        r.truncation_depth, r.decision_ply, r.late_ply, r.late_threshold,
        r.truncation_ply, r.cube_ply, r.cube_late_ply,
        hooks.progress ? &hooks : nullptr);
    if (direct.is_cancelled()) throw RolloutCancelled();
    return decision;
}

// Ranked plays at the handle's level. Ply levels: the checker_play_fast
// binding. Rollout levels: batch_rollout_checker's single-position branch.
std::vector<DirectMoveEval> ranked_moves(const bgsage_engine& engine, const Board& board,
                                         int die1, int die2, const CubeInfo& ci) {
    const DirectCubefulEngine& direct = *engine.direct;
    if (engine.kind == BGSAGE_KIND_PLY) {
        if (engine.n_plies <= 1) return direct.analyze_checker_1ply(board, die1, die2, ci, true);
        return direct.analyze_checker_nply(
            board, die1, die2, ci, engine.n_plies, engine.filter_max_moves,
            engine.filter_threshold, true, nullptr, engine.threads);
    }
    const RolloutArgs& r = engine.rollout;
    DirectCubefulEngine::RolloutHooks hooks;
    if (engine.progress_fn != nullptr) {
        const bgsage_progress_fn fn = engine.progress_fn;
        void* const user = engine.progress_user;
        hooks.progress = [fn, user](int done, int total) { fn(user, done, total); };
    }
    std::vector<DirectMoveEval> moves = direct.evaluate_checker_rollout(
        board, die1, die2, ci, r.level, r.n_trials_override, r.seed,
        engine.filter_max_moves, engine.filter_threshold, engine.threads,
        r.truncation_depth, r.decision_ply, r.late_ply, r.late_threshold,
        r.truncation_ply, r.cube_ply, r.cube_late_ply,
        nullptr, hooks.progress ? &hooks : nullptr);
    if (direct.is_cancelled()) throw RolloutCancelled();
    return moves;
}

}  // namespace

void bgsage_rollout_config_init(bgsage_rollout_config* config) {
    if (config == nullptr) return;
    std::memset(config, 0, sizeof(*config));
    config->level = BGSAGE_ROLLOUT_FULL;
    config->n_trials = kDefaultRolloutTrials;
    config->truncation_depth = kDefaultRolloutTruncation;
    config->decision_ply = kDefaultRolloutDecisionPly;
    config->truncation_ply = BGSAGE_ROLLOUT_INHERIT;
    config->late_ply = BGSAGE_ROLLOUT_INHERIT;
    config->late_threshold = kDefaultRolloutLateThreshold;
    config->cube_ply = BGSAGE_ROLLOUT_INHERIT;
    config->cube_late_ply = BGSAGE_ROLLOUT_INHERIT;
    config->seed = kDefaultRolloutSeed;
}

int bgsage_rollout_level_params(int level, bgsage_rollout_config* out) {
    if (out == nullptr || level < BGSAGE_ROLLOUT_FULL || level > BGSAGE_ROLLOUT_3T) {
        return BGSAGE_E_INVALID_ARG;
    }
    bgsage_rollout_config_init(out);
    out->level = level;
    if (level == BGSAGE_ROLLOUT_FULL) {
        // Unset plies follow decision_ply (resolve_rollout above).
        out->truncation_ply = out->decision_ply;
        out->late_ply = out->decision_ply;
        out->cube_ply = out->decision_ply;
        out->cube_late_ply = out->decision_ply;
        return BGSAGE_OK;
    }
    // The level table of DirectCubefulEngine::evaluate_cube_rollout, with no
    // overrides applied. Keep the two in step when the engine is upgraded.
    out->n_trials = DirectCubefulEngine::rollout_n_trials(level, kEngineLevelTrials);
    out->truncation_depth = level >= BGSAGE_ROLLOUT_2T ? 7 : 5;
    out->decision_ply = level >= BGSAGE_ROLLOUT_3T ? 3 : (level == BGSAGE_ROLLOUT_2T ? 2 : 1);
    out->late_ply = level >= BGSAGE_ROLLOUT_3T ? 2 : 1;
    out->late_threshold = level >= BGSAGE_ROLLOUT_3T ? 2 : 1;
    out->truncation_ply = out->decision_ply;
    out->cube_ply = out->decision_ply;
    out->cube_late_ply = level == BGSAGE_ROLLOUT_2T ? out->cube_ply : out->late_ply;
    return BGSAGE_OK;
}

bgsage_engine* bgsage_engine_create(
    const bgsage_engine_config* config, char* err, size_t errlen) {
    if (config == nullptr || config->model_path == nullptr || config->model_path[0] == '\0') {
        set_error(err, errlen, "invalid engine config: model_path is required");
        return nullptr;
    }
    if (config->kind == BGSAGE_KIND_PLY) {
        if (config->n_plies < kMinPlies || config->n_plies > kMaxPlies) {
            set_error(err, errlen, "n_plies must be 1..4");
            return nullptr;
        }
    } else if (config->kind == BGSAGE_KIND_ROLLOUT) {
        const int level = config->rollout.level;
        if (level < BGSAGE_ROLLOUT_FULL || level > BGSAGE_ROLLOUT_3T) {
            set_error(err, errlen, "rollout level must be BGSAGE_ROLLOUT_FULL, _1T, _2T or _3T");
            return nullptr;
        }
        if (level == BGSAGE_ROLLOUT_FULL &&
            (config->rollout.n_trials <= 0 || config->rollout.truncation_depth < 0 ||
             config->rollout.decision_ply < kMinPlies || config->rollout.decision_ply > kMaxPlies ||
             config->rollout.late_threshold < 0)) {
            set_error(err, errlen,
                      "full rollout needs n_trials > 0, truncation_depth >= 0, "
                      "decision_ply 1..4 and late_threshold >= 0");
            return nullptr;
        }
    } else {
        set_error(err, errlen, "unknown engine kind");
        return nullptr;
    }
    try {
        auto engine = std::make_unique<bgsage_engine>();
        engine->kind = config->kind;
        engine->n_plies = config->n_plies;
        engine->filter_max_moves =
            config->filter_max_moves > 0 ? config->filter_max_moves : kDefaultFilterMaxMoves;
        engine->filter_threshold =
            config->filter_threshold > 0 ? (float)config->filter_threshold : kDefaultFilterThreshold;
        engine->threads = config->threads > 0
            ? config->threads
            : (int)std::max(1u, std::thread::hardware_concurrency());
        if (config->kind == BGSAGE_KIND_ROLLOUT) engine->rollout = resolve_rollout(config->rollout);

        engine->direct = std::make_unique<DirectCubefulEngine>(std::string(config->model_path));
        if (!engine->direct->has_cubeless_head()) {
            set_error(err, errlen, kErrNoCubelessHead);
            return nullptr;
        }
        // DirectCubefulAnalyzer.__init__: bifurcation policy 1, threshold 0.005.
        engine->direct->set_bifurcation_policy(1, 0.005f);
        return engine.release();
    } catch (const std::exception& ex) {
        set_error(err, errlen, ex.what());
        return nullptr;
    }
}

void bgsage_engine_destroy(bgsage_engine* engine) { delete engine; }

void bgsage_engine_set_progress(bgsage_engine* engine, bgsage_progress_fn fn, void* user) {
    if (engine == nullptr) return;
    engine->progress_fn = fn;
    engine->progress_user = user;
}

void bgsage_engine_cancel(bgsage_engine* engine) {
    if (engine != nullptr) engine->direct->cancel();
}

void bgsage_engine_reset_cancel(bgsage_engine* engine) {
    if (engine != nullptr) engine->direct->reset_cancel();
}

const char* bgsage_capi_version(void) { return kVersion; }

int bgsage_cube_action(
    bgsage_engine* engine, const int board_in[BGSAGE_BOARD_SIZE],
    const bgsage_cube_ctx* cube, bgsage_cube_result* out,
    char* err, size_t errlen) {
    if (engine == nullptr || board_in == nullptr || cube == nullptr || out == nullptr) {
        set_error(err, errlen, kErrInvalidArgument);
        return BGSAGE_E_INVALID_ARG;
    }
    try {
        const DirectCubeDecision decision =
            cube_decision(*engine, to_board(board_in), make_cube_info(*cube));
        if (!decision.has_cubeless) {
            set_error(err, errlen, kErrNoCubelessResult);
            return BGSAGE_E_EVAL_FAILED;
        }
        out->probs = to_probs(decision.probs);
        out->cubeless = decision.cubeless_equity;
        out->equity_nd = decision.equity_nd;
        out->equity_dt = decision.equity_dt;
        out->equity_dp = decision.equity_dp;
        out->optimal_equity = decision.optimal_equity;
        out->should_double = decision.should_double ? 1 : 0;
        out->should_take = decision.should_take ? 1 : 0;
        out->is_beaver = decision.is_beaver ? 1 : 0;
        return BGSAGE_OK;
    } catch (const RolloutCancelled&) {
        set_error(err, errlen, kErrCancelled);
        return BGSAGE_E_CANCELLED;
    } catch (const std::exception& ex) {
        set_error(err, errlen, ex.what());
        return BGSAGE_E_EVAL_FAILED;
    }
}

int bgsage_post_move(
    bgsage_engine* engine, const int board_in[BGSAGE_BOARD_SIZE],
    const bgsage_cube_ctx* cube, bgsage_eval* out, char* err, size_t errlen) {
    if (engine == nullptr || board_in == nullptr || cube == nullptr || out == nullptr) {
        set_error(err, errlen, kErrInvalidArgument);
        return BGSAGE_E_INVALID_ARG;
    }
    try {
        // DirectCubefulAnalyzer.post_move_analytics: the opponent is on roll
        // and may use the cube, so the position is worth minus the opponent's
        // best cube action, with the opponent's distribution inverted.
        bgsage_cube_ctx opponent_ctx = *cube;
        opponent_ctx.owner = flipped_owner(cube->owner);
        std::swap(opponent_ctx.away1, opponent_ctx.away2);

        const DirectCubeDecision opponent = cube_decision(
            *engine, flip(to_board(board_in)), make_cube_info(opponent_ctx));
        if (!opponent.has_cubeless) {
            set_error(err, errlen, kErrNoCubelessResult);
            return BGSAGE_E_EVAL_FAILED;
        }
        out->probs = {1.0 - opponent.probs[0], opponent.probs[3], opponent.probs[4],
                      opponent.probs[1], opponent.probs[2]};
        out->cubeless = -(double)opponent.cubeless_equity;
        out->cubeful = -(double)opponent.optimal_equity;
        return BGSAGE_OK;
    } catch (const RolloutCancelled&) {
        set_error(err, errlen, kErrCancelled);
        return BGSAGE_E_CANCELLED;
    } catch (const std::exception& ex) {
        set_error(err, errlen, ex.what());
        return BGSAGE_E_EVAL_FAILED;
    }
}

int bgsage_pre_roll(
    bgsage_engine* engine, const int board_in[BGSAGE_BOARD_SIZE],
    const bgsage_cube_ctx* cube, bgsage_eval* out, char* err, size_t errlen) {
    if (engine == nullptr || board_in == nullptr || cube == nullptr || out == nullptr) {
        set_error(err, errlen, kErrInvalidArgument);
        return BGSAGE_E_INVALID_ARG;
    }
    try {
        // Flip to the just-moved player's perspective, evaluate post-move,
        // invert back to the mover — with the cube context flipped alongside.
        bgsage_cube_ctx flipped_ctx = *cube;
        flipped_ctx.owner = flipped_owner(cube->owner);
        std::swap(flipped_ctx.away1, flipped_ctx.away2);

        const Board flipped = flip(to_board(board_in));
        int flipped_arr[BGSAGE_BOARD_SIZE];
        from_board(flipped, flipped_arr);

        bgsage_eval opp{};
        const int rc = bgsage_post_move(engine, flipped_arr, &flipped_ctx, &opp, err, errlen);
        if (rc != BGSAGE_OK) return rc;

        out->probs = {1.0 - opp.probs.win, opp.probs.lose_gammon,
                      opp.probs.lose_backgammon, opp.probs.win_gammon,
                      opp.probs.win_backgammon};
        out->cubeless = -opp.cubeless;
        out->cubeful = -opp.cubeful;
        return BGSAGE_OK;
    } catch (const std::exception& ex) {
        set_error(err, errlen, ex.what());
        return BGSAGE_E_EVAL_FAILED;
    }
}

int bgsage_checker_play(
    bgsage_engine* engine, const int board_in[BGSAGE_BOARD_SIZE],
    int die1, int die2, const bgsage_cube_ctx* cube,
    bgsage_move* out, int max_moves, int* n_out, char* err, size_t errlen) {
    if (engine == nullptr || board_in == nullptr || cube == nullptr ||
        out == nullptr || n_out == nullptr || max_moves <= 0 ||
        die1 < 1 || die1 > 6 || die2 < 1 || die2 > 6) {
        set_error(err, errlen, kErrInvalidArgument);
        return BGSAGE_E_INVALID_ARG;
    }
    try {
        const std::vector<DirectMoveEval> moves = ranked_moves(
            *engine, to_board(board_in), die1, die2, make_cube_info(*cube));
        if ((int)moves.size() > max_moves) {
            set_error(err, errlen,
                      "move buffer holds " + std::to_string(max_moves) + " entries, " +
                      std::to_string(moves.size()) + " needed");
            return BGSAGE_E_BUFFER_SMALL;
        }
        for (size_t i = 0; i < moves.size(); ++i) {
            const DirectMoveEval& move = moves[i];
            if (!move.has_cubeless) {
                set_error(err, errlen, kErrNoCubelessResult);
                return BGSAGE_E_EVAL_FAILED;
            }
            from_board(move.board, out[i].board);
            out[i].probs = to_probs(move.probs);
            out[i].cubeless = move.cubeless_equity;
            out[i].cubeful = move.equity;
            out[i].equity_diff = move.equity_diff;
        }
        *n_out = (int)moves.size();
        return BGSAGE_OK;
    } catch (const RolloutCancelled&) {
        set_error(err, errlen, kErrCancelled);
        return BGSAGE_E_CANCELLED;
    } catch (const std::exception& ex) {
        set_error(err, errlen, ex.what());
        return BGSAGE_E_EVAL_FAILED;
    }
}
