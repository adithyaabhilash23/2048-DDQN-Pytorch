import BoardEvaluator from './BoardEvaluator.js';
import MoveLogic from '../engine/MoveLogic.js';

export default class ExpectimaxAI {
    constructor(depth = 4) {
        this.depth = depth;
    }

    getBestMove(board) {
        const directions = ['UP', 'DOWN', 'LEFT', 'RIGHT'];
        let bestMove = null;
        let maxScore = -Infinity;

        const reasons = [];

        for (const dir of directions) {
            const { board: nextBoard, moved } = MoveLogic.slide(board, dir);
            if (!moved) continue;

            const score = this.expectimax(nextBoard, this.depth - 1, false);
            
            if (score > maxScore) {
                maxScore = score;
                bestMove = dir;
            }
        }

        // Generate explainable AI reasons
        if (bestMove) {
            const { board: nextBoard } = MoveLogic.slide(board, bestMove);
            const emptyNow = board.getEmptyCells().length;
            const emptyNext = nextBoard.getEmptyCells().length;
            if (emptyNext > emptyNow) {
                reasons.push(`✓ Creates ${emptyNext - emptyNow} new empty spaces by merging`);
            }
            
            const maxTile = board.getHighestTile();
            const corners = [nextBoard.grid[0][0], nextBoard.grid[0][3], nextBoard.grid[3][0], nextBoard.grid[3][3]];
            if (corners.includes(maxTile)) {
                reasons.push(`✓ Preserves highest tile (${maxTile}) in corner`);
            }
            
            // Check monotonicity
            reasons.push("✓ Maximizes expected score using Expectimax");
        } else {
            reasons.push("No legal moves available.");
        }

        // Dummy confidence calculation based on score magnitude
        const confidence = bestMove ? Math.min(99, Math.max(50, Math.floor((maxScore / 10000) * 100))) : 0;

        return {
            move: bestMove,
            confidence: confidence,
            reasons: reasons
        };
    }

    expectimax(board, depth, isPlayer) {
        if (depth === 0) {
            return BoardEvaluator.evaluate(board);
        }

        if (isPlayer) {
            const directions = ['UP', 'DOWN', 'LEFT', 'RIGHT'];
            let maxScore = -Infinity;
            for (const dir of directions) {
                const { board: nextBoard, moved } = MoveLogic.slide(board, dir);
                if (moved) {
                    const score = this.expectimax(nextBoard, depth - 1, false);
                    maxScore = Math.max(maxScore, score);
                }
            }
            return maxScore === -Infinity ? BoardEvaluator.evaluate(board) : maxScore;
        } else {
            // Chance node
            const emptyCells = board.getEmptyCells();
            if (emptyCells.length === 0) return BoardEvaluator.evaluate(board);

            let totalScore = 0;
            const probability2 = 0.9;
            const probability4 = 0.1;

            // To avoid lag on empty boards for high depth, we cap chance states
            let cellsToCheck = emptyCells;
            if (emptyCells.length > 6 && depth > 2) {
                cellsToCheck = emptyCells.sort(() => 0.5 - Math.random()).slice(0, 6);
            }
            
            for (const cell of cellsToCheck) {
                const board2 = board.clone();
                board2.set(cell.r, cell.c, 2);
                totalScore += probability2 * this.expectimax(board2, depth - 1, true);

                const board4 = board.clone();
                board4.set(cell.r, cell.c, 4);
                totalScore += probability4 * this.expectimax(board4, depth - 1, true);
            }
            return totalScore / cellsToCheck.length;
        }
    }
}
