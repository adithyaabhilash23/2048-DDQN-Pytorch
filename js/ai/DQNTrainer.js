import GameEngine from '../engine/GameEngine.js';
import { DQNAgent } from './DQNAgent.js';

export class DQNTrainer {
    constructor() {
        this.agent = new DQNAgent();
        this.episodes = 0;
        this.totalSteps = 0;
        this.training = false;
        
        this.onEpisodeEnd = null; // Callback for UI updates
    }

    startTraining(episodesToRun) {
        this.training = true;
        this.runEpisodes(episodesToRun);
    }

    stopTraining() {
        this.training = false;
    }

    async runEpisodes(targetEpisodes) {
        let currentEps = 0;

        while (this.training && currentEps < targetEpisodes) {
            let engine = new GameEngine();
            let done = false;
            let episodeScore = 0;
            let steps = 0;

            let state = this.agent.getState(engine.board);

            while (!done) {
                // Find available moves to prevent getting stuck
                const availableMoves = ['UP', 'RIGHT', 'DOWN', 'LEFT'].filter(dir => {
                    const clone = engine.clone();
                    return clone.move(dir);
                });

                if (availableMoves.length === 0) {
                    break;
                }

                let actionIndex = this.agent.act(state, availableMoves);
                let moveDir = this.agent.actions[actionIndex];

                // Execute move
                let previousScore = engine.getScore();
                let previousMax = engine.board.getHighestTile();
                let moved = engine.move(moveDir);

                if (!moved) {
                    // This shouldn't happen with our filter, but just in case
                    actionIndex = Math.floor(Math.random() * 4);
                    moveDir = this.agent.actions[actionIndex];
                    engine.move(moveDir);
                }

                let nextState = this.agent.getState(engine.board);
                done = engine.isGameOver();
                
                // Reward shaping
                let reward = 0;
                let newMax = engine.board.getHighestTile();
                let scoreGain = engine.getScore() - previousScore;
                
                if (scoreGain > 0) {
                    reward += Math.log2(scoreGain); // Reward merges
                }
                if (newMax > previousMax) {
                    reward += 10; // Big reward for discovering a new highest tile
                }
                if (done) {
                    reward -= 50; // Death penalty
                }

                // Push to memory
                this.agent.memory.push(state, actionIndex, reward, nextState, done);

                // Train one step
                this.agent.train();

                state = nextState;
                steps++;
                this.totalSteps++;
            }

            this.episodes++;
            currentEps++;

            if (this.onEpisodeEnd) {
                this.onEpisodeEnd({
                    episode: this.episodes,
                    score: engine.getScore(),
                    maxTile: engine.board.getHighestTile(),
                    steps: steps,
                    epsilon: this.agent.epsilon
                });
            }

            // Yield to main thread every episode so the browser doesn't freeze
            await new Promise(resolve => setTimeout(resolve, 0));
        }
    }
}
