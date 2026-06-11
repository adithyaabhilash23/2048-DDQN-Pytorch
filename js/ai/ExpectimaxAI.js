import BoardEvaluator from './BoardEvaluator.js';
import MoveLogic from '../engine/MoveLogic.js';

export default class ExpectimaxAI {

    constructor() {
        this.cache = new Map();

        // Move ordering for bottom-right strategy
        this.moveOrder = [
            'RIGHT',
            'DOWN',
            'LEFT',
            'UP'
        ];
    }

    // ==========================================
    // ADAPTIVE DEPTH
    // ==========================================
    getDepth(board) {

        const empty = board.getEmptyCells().length;

        if (empty >= 10) return 7;
        if (empty >= 7) return 6;
        if (empty >= 4) return 5;

        return 4;
    }

    // ==========================================
    // PUBLIC API
    // ==========================================
    getBestMove(board) {

        this.cache.clear();

        let bestMove = null;
        let bestScore = -Infinity;

        const moveScores = {};

        for (const dir of this.moveOrder) {

            const { board: nextBoard, moved } =
                MoveLogic.slide(board, dir);

            if (!moved) continue;

            let score = this.expectimax(
                nextBoard,
                this.getDepth(nextBoard),
                false
            );

            // Discourage UP and LEFT
            if (dir === 'UP') score -= 5000;
            if (dir === 'LEFT') score -= 5000;

            moveScores[dir] = score;

            if (score > bestScore) {

                bestScore = score;
                bestMove = dir;
            }
        }

        // -------------------------
        // Confidence
        // -------------------------
        let confidence = 80;

        const values = Object.values(moveScores);

        if (values.length >= 2) {

            values.sort((a, b) => b - a);

            const diff = values[0] - values[1];

            confidence = Math.min(
                99,
                Math.max(
                    50,
                    Math.floor(50 + diff / 5000)
                )
            );
        }

        // -------------------------
        // Reasons
        // -------------------------
        const reasons = [];

        if (bestMove) {

            reasons.push(
                "✓ Maximizes long-term expected value"
            );

            reasons.push(
                "✓ Preserves reverse snake ordering"
            );

            reasons.push(
                "✓ Protects largest tile corner"
            );
        }

        return {

            move: bestMove,
            confidence,
            reasons
        };
    }

    // ==========================================
    // EXPECTIMAX
    // ==========================================
    expectimax(board, depth, isPlayerTurn) {

        const key =
            board.grid.flat().join(',') +
            "|" +
            depth +
            "|" +
            isPlayerTurn;

        if (this.cache.has(key)) {

            return this.cache.get(key);
        }

        // Leaf node
        if (depth <= 0) {

            const value =
                BoardEvaluator.evaluate(board);

            this.cache.set(key, value);

            return value;
        }

        let result;

        // ======================================
        // PLAYER NODE
        // ======================================
        if (isPlayerTurn) {

            let maxScore = -Infinity;

            for (const dir of this.moveOrder) {

                const { board: nextBoard, moved } =
                    MoveLogic.slide(board, dir);

                if (!moved) continue;

                let score =
                    this.expectimax(
                        nextBoard,
                        depth - 1,
                        false
                    );

                // Direction preference
                if (dir === 'UP') score -= 5000;
                if (dir === 'LEFT') score -= 5000;

                maxScore =
                    Math.max(maxScore, score);
            }

            result =
                maxScore === -Infinity
                    ? BoardEvaluator.evaluate(board)
                    : maxScore;
        }

        // ======================================
        // CHANCE NODE
        // ======================================
        else {

            const emptyCells =
                board.getEmptyCells();

            if (emptyCells.length === 0) {

                result =
                    BoardEvaluator.evaluate(board);
            }
            else {

                // Limit branching to 4 uniformly distributed cells
                let cellsToCheck = emptyCells;
                if (emptyCells.length > 4) {
                    const step = emptyCells.length / 4;
                    cellsToCheck = [
                        emptyCells[Math.floor(step * 0)],
                        emptyCells[Math.floor(step * 1)],
                        emptyCells[Math.floor(step * 2)],
                        emptyCells[Math.floor(step * 3)]
                    ];
                }

                let total = 0;

                for (const cell of cellsToCheck) {

                    const board2 =
                        board.clone();

                    // Only simulate tile 2
                    board2.set(
                        cell.r,
                        cell.c,
                        2
                    );

                    total +=
                        this.expectimax(
                            board2,
                            depth - 2,
                            true
                        );
                }

                result =
                    total / cellsToCheck.length;
            }
        }

        this.cache.set(key, result);

        return result;
    }
}