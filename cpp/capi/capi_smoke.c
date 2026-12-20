/* SPDX-License-Identifier: AGPL-3.0-or-later
 * Smoke test: load the Stage 13 model, evaluate the starting position.
 * Usage: capi_smoke <path to sl_s13_cubeful.dcfn>
 */
#include <stdio.h>
#include <string.h>

#include "bgbot/capi.h"

static const int kStartingBoard[BGSAGE_BOARD_SIZE] = {
    0, -2, 0, 0, 0, 0, 5, 0, 3, 0, 0, 0, -5,
    5, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0,
};

int main(int argc, char** argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: capi_smoke <model.dcfn>\n");
        return 2;
    }

    char err[512] = {0};
    bgsage_engine_config config;
    memset(&config, 0, sizeof(config));
    config.model_path = argv[1];
    config.kind = BGSAGE_KIND_PLY;
    config.n_plies = 1;
    config.threads = 1;

    bgsage_engine* engine = bgsage_engine_create(&config, err, sizeof(err));
    if (engine == NULL) {
        fprintf(stderr, "create failed: %s\n", err);
        return 1;
    }
    printf("capi %s: engine created\n", bgsage_capi_version());

    bgsage_cube_ctx cube = {1, BGSAGE_OWNER_CENTERED, 0, 0, 0, 1, 1};

    bgsage_eval pre;
    if (bgsage_pre_roll(engine, kStartingBoard, &cube, &pre, err, sizeof(err)) != BGSAGE_OK) {
        fprintf(stderr, "pre_roll failed: %s\n", err);
        return 1;
    }
    printf("start pre-roll: win=%.4f eq=%+.4f cf=%+.4f\n",
           pre.probs.win, pre.cubeless, pre.cubeful);

    bgsage_move moves[64];
    int n_moves = 0;
    if (bgsage_checker_play(engine, kStartingBoard, 3, 1, &cube,
                            moves, 64, &n_moves, err, sizeof(err)) != BGSAGE_OK) {
        fprintf(stderr, "checker_play failed: %s\n", err);
        return 1;
    }
    printf("3-1: %d moves; best eq=%+.4f win=%.4f (p8=%d p5=%d p6=%d)\n",
           n_moves, moves[0].cubeful, moves[0].probs.win,
           moves[0].board[8], moves[0].board[5], moves[0].board[6]);
    if (n_moves < 2 || moves[0].equity_diff != 0.0 || moves[1].equity_diff > 0.0 ||
        moves[1].cubeful > moves[0].cubeful) {
        fprintf(stderr, "FAIL: moves are not ranked best first (diffs %+.4f, %+.4f)\n",
                moves[0].equity_diff, n_moves > 1 ? moves[1].equity_diff : 0.0);
        return 1;
    }

    bgsage_cube_result cr;
    if (bgsage_cube_action(engine, kStartingBoard, &cube, &cr, err, sizeof(err)) != BGSAGE_OK) {
        fprintf(stderr, "cube_action failed: %s\n", err);
        return 1;
    }
    printf("cube: ND=%+.4f DT=%+.4f DP=%+.4f double=%d take=%d\n",
           cr.equity_nd, cr.equity_dt, cr.equity_dp, cr.should_double, cr.should_take);

    /* The 3-1 best play must make the 5-point: two checkers on 5, and
     * 8/6 reduced by one each. */
    if (moves[0].board[5] != 2 || moves[0].board[8] != 2 || moves[0].board[6] != 4) {
        fprintf(stderr, "FAIL: best 3-1 is not 8/5 6/5\n");
        return 1;
    }
    if (pre.probs.win < 0.5 || pre.probs.win > 0.58) {
        fprintf(stderr, "FAIL: start win prob out of range\n");
        return 1;
    }
    /* A list that does not fit is refused, never cut short. */
    bgsage_move one_move[1];
    if (bgsage_checker_play(engine, kStartingBoard, 3, 1, &cube,
                            one_move, 1, &n_moves, err, sizeof(err)) != BGSAGE_E_BUFFER_SMALL) {
        fprintf(stderr, "FAIL: a 1-entry buffer was not refused as too small\n");
        return 1;
    }

    bgsage_rollout_config two_t, three_t;
    if (bgsage_rollout_level_params(BGSAGE_ROLLOUT_2T, &two_t) != BGSAGE_OK ||
        bgsage_rollout_level_params(BGSAGE_ROLLOUT_3T, &three_t) != BGSAGE_OK ||
        bgsage_rollout_level_params(BGSAGE_ROLLOUT_3T + 1, &three_t) != BGSAGE_E_INVALID_ARG) {
        fprintf(stderr, "FAIL: rollout level params\n");
        return 1;
    }
    printf("2T: %d trials depth %d checker %d->%d cube %d->%d\n",
           two_t.n_trials, two_t.truncation_depth, two_t.decision_ply, two_t.late_ply,
           two_t.cube_ply, two_t.cube_late_ply);
    printf("3T: %d trials depth %d checker %d->%d cube %d->%d\n",
           three_t.n_trials, three_t.truncation_depth, three_t.decision_ply, three_t.late_ply,
           three_t.cube_ply, three_t.cube_late_ply);

    bgsage_engine_destroy(engine);
    printf("SMOKE OK\n");
    return 0;
}
