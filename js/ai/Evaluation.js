// ============================================================
// Evaluation Mode
// Runs the trained DQN agent without exploration (epsilon = 0)
// to measure true performance.
// ============================================================

import GameEngine from '../engine/GameEngine.js';

export default class Evaluation {

    /**
     * Run N evaluation games with greedy policy (no exploration).
     * @param {DuelingDDQNAgent} agent
     * @param {number} numGames
     * @param {Function} onGameEnd - callback per game
     * @returns {Object} aggregate results
     */
    static async run(agent, numGames = 100, onGameEnd = null) {
        const originalEpsilon = agent.epsilon;
        agent.epsilon = 0; // Pure exploitation

        const results = {
            scores: [],
            maxTiles: [],
            steps: [],
            bestScore: 0,
            avgScore: 0,
            highestTile: 0,
            tileDistribution: {}
        };

        for (let g = 0; g < numGames; g++) {
            const engine = new GameEngine();
            let state = agent.getState(engine.board);
            let done = false;
            let gameSteps = 0;

            while (!done) {
                const available = agent.getAvailableMoves(engine.board);
                if (available.length === 0) break;

                const action = agent.selectAction(state, available);
                engine.move(agent.actions[action]);

                state = agent.getState(engine.board);
                done = engine.isGameOver();
                gameSteps++;
            }

            const score = engine.getScore();
            const maxTile = engine.board.getHighestTile();

            results.scores.push(score);
            results.maxTiles.push(maxTile);
            results.steps.push(gameSteps);

            if (score > results.bestScore) results.bestScore = score;
            if (maxTile > results.highestTile) results.highestTile = maxTile;

            const key = maxTile.toString();
            results.tileDistribution[key] = (results.tileDistribution[key] || 0) + 1;

            if (onGameEnd) {
                onGameEnd({
                    game: g + 1,
                    total: numGames,
                    score,
                    maxTile,
                    steps: gameSteps
                });
            }

            // Yield to browser
            if (g % 10 === 0) {
                await tf.nextFrame();
            }
        }

        // Restore epsilon
        agent.epsilon = originalEpsilon;

        // Compute averages
        results.avgScore = Math.round(
            results.scores.reduce((a, b) => a + b, 0) / results.scores.length
        );

        return results;
    }
}
