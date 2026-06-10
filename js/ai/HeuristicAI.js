import BoardEvaluator from './BoardEvaluator.js';
import MoveLogic from '../engine/MoveLogic.js';

export default class HeuristicAI {
    getBestMove(board) {
        const directions = ['UP', 'DOWN', 'LEFT', 'RIGHT'];
        let bestMove = null;
        let maxScore = -Infinity;

        for (const dir of directions) {
            const { board: nextBoard, moved } = MoveLogic.slide(board, dir);
            if (!moved) continue;

            const score = BoardEvaluator.evaluate(nextBoard);
            if (score > maxScore) {
                maxScore = score;
                bestMove = dir;
            }
        }

        return {
            move: bestMove,
            confidence: bestMove ? 80 : 0,
            reasons: ["Evaluated using static heuristics", "Found best immediate state"]
        };
    }
}
