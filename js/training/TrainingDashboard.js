// ============================================================
// Training Dashboard
// Live UI for monitoring DQN training metrics in real-time.
// ============================================================

export default class TrainingDashboard {
    constructor(containerId = 'training-dashboard') {
        this.container = document.getElementById(containerId);
        if (!this.container) return;

        this._buildUI();
        this._chartData = {
            scores: [],
            losses: [],
            epsilons: [],
            labels: []
        };
    }

    _buildUI() {
        this.container.innerHTML = `
            <div class="ml-dashboard-header">
                <h3>🧠 Dueling DDQN Research Dashboard</h3>
                <div class="ml-controls">
                    <button id="btn-start-training">▶ Start Polling</button>
                    <button id="btn-pause-training" disabled>⏸ Pause</button>
                    <button id="btn-stop-training" disabled>⏹ Stop</button>
                </div>
            </div>

            <div class="ml-dashboard-body">
                <div class="ml-row ml-row-1">
                    <div class="ml-chart-box" style="flex:1;">
                        <h4 style="margin-bottom: 10px; color: #8b949e;">TRAINING</h4>
                        <div class="ml-eval-grid" style="grid-template-columns: repeat(2, 1fr);">
                            <div class="ml-metric-card"><span class="ml-metric-label">Episode</span><span class="ml-metric-value" id="metric-episode">0</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Loss</span><span class="ml-metric-value" id="metric-loss">0.0000</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Epsilon</span><span class="ml-metric-value" id="metric-epsilon">1.000</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Learning Rate</span><span class="ml-metric-value" id="hp-lr">0.0001</span></div>
                        </div>
                    </div>

                    <div class="ml-chart-box" style="flex:1.5;">
                        <h4 style="margin-bottom: 10px; color: #8b949e;">PERFORMANCE</h4>
                        <div class="ml-eval-grid" style="grid-template-columns: repeat(3, 1fr);">
                            <div class="ml-metric-card"><span class="ml-metric-label">Average Score</span><span class="ml-metric-value" id="metric-avg-score">0</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Best Score</span><span class="ml-metric-value" id="metric-best-score">0</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Current Score</span><span class="ml-metric-value" id="metric-score">0</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Games/sec</span><span class="ml-metric-value" id="metric-gps">0</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Steps/sec</span><span class="ml-metric-value" id="metric-sps">0</span></div>
                        </div>
                    </div>
                </div>

                <div class="ml-row ml-row-2">
                    <div class="ml-chart-box">
                        <h4 style="margin-bottom: 10px; color: #8b949e;">MEMORY</h4>
                        <div class="ml-eval-grid" style="grid-template-columns: repeat(2, 1fr);">
                            <div class="ml-metric-card"><span class="ml-metric-label">Replay Size</span><span class="ml-metric-value" id="metric-memory">0</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Replay Capacity</span><span class="ml-metric-value" id="hp-memcap">0</span></div>
                        </div>
                    </div>

                    <div class="ml-chart-box">
                        <h4 style="margin-bottom: 10px; color: #8b949e;">HARDWARE</h4>
                        <div class="ml-eval-grid" style="grid-template-columns: repeat(2, 1fr);">
                            <div class="ml-metric-card"><span class="ml-metric-label">GPU Name</span><span class="ml-metric-value" id="hp-gpu" style="font-size:0.8rem">-</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">CUDA Status</span><span class="ml-metric-value" id="hp-cuda">-</span></div>
                        </div>
                    </div>
                    
                    <div class="ml-chart-box">
                        <h4 style="margin-bottom: 10px; color: #8b949e;">TILES</h4>
                        <div class="ml-eval-grid" style="grid-template-columns: repeat(3, 1fr);">
                            <div class="ml-metric-card"><span class="ml-metric-label">Current Max Tile</span><span class="ml-metric-value" id="metric-highest-tile">0</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Highest Tile Ever</span><span class="ml-metric-value" id="metric-highest-ever">0</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Average Max Tile</span><span class="ml-metric-value" id="metric-avg-tile">0</span></div>
                        </div>
                    </div>
                </div>

                <div class="ml-row ml-row-3">
                    <div class="ml-chart-box" style="flex:1.5;">
                        <h4 style="margin-bottom: 10px; color: #8b949e;">SUCCESS RATES</h4>
                        <div class="ml-eval-grid" style="grid-template-columns: repeat(3, 1fr);">
                            <div class="ml-metric-card"><span class="ml-metric-label">512 Success %</span><span class="ml-metric-value" id="success-512">0%</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">1024 Success %</span><span class="ml-metric-value" id="success-1024">0%</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">2048 Success %</span><span class="ml-metric-value" id="success-2048">0%</span></div>
                        </div>
                    </div>

                    <div class="ml-chart-box" style="flex:1;">
                        <h4 style="margin-bottom: 10px; color: #8b949e;">PROGRESS</h4>
                        <div class="ml-eval-grid" style="grid-template-columns: repeat(2, 1fr);">
                            <div class="ml-metric-card"><span class="ml-metric-label">Elapsed Time</span><span class="ml-metric-value" id="metric-time">00:00</span></div>
                            <div class="ml-metric-card"><span class="ml-metric-label">Episodes Remaining</span><span class="ml-metric-value" id="metric-remaining">0</span></div>
                        </div>
                    </div>
                </div>

                <!-- Graphs -->
                <div class="ml-row ml-row-4">
                    <div class="ml-chart-box"><h4>Score History</h4><div class="ml-chart-container"><canvas id="c-score"></canvas></div></div>
                    <div class="ml-chart-box"><h4>Loss History</h4><div class="ml-chart-container"><canvas id="c-loss"></canvas></div></div>
                    <div class="ml-chart-box"><h4>Avg Score History</h4><div class="ml-chart-container"><canvas id="c-avg-score"></canvas></div></div>
                    <div class="ml-chart-box"><h4>Highest Tile History</h4><div class="ml-chart-container"><canvas id="c-high-tile"></canvas></div></div>
                </div>

                <div class="ml-row ml-row-5">
                    <div class="ml-chart-box"><h4>Epsilon Decay</h4><div class="ml-chart-container"><canvas id="c-eps"></canvas></div></div>
                    <div class="ml-chart-box"><h4>Games/sec History</h4><div class="ml-chart-container"><canvas id="c-gps"></canvas></div></div>
                    <div class="ml-chart-box"><h4>Steps/sec History</h4><div class="ml-chart-container"><canvas id="c-sps"></canvas></div></div>
                </div>
            </div>
        `;
    }

    // ========================================================
    // UPDATE METRICS
    // ========================================================
    updateStats(stats) {
        // TRAINING
        this._setText('metric-episode', stats.episode.toLocaleString());
        this._setText('metric-loss', stats.loss.toFixed(6));
        this._setText('metric-epsilon', stats.epsilon.toFixed(4));
        this._setText('hp-lr', stats.learningRate);

        // PERFORMANCE
        this._setText('metric-avg-score', stats.avgScore.toLocaleString());
        this._setText('metric-best-score', stats.bestScore.toLocaleString());
        this._setText('metric-score', stats.currentScore.toLocaleString());
        this._setText('metric-gps', stats.gamesPerSecond.toFixed(1));
        this._setText('metric-sps', stats.stepsPerSecond.toFixed(1));

        // MEMORY
        this._setText('metric-memory', stats.memorySize.toLocaleString());
        this._setText('hp-memcap', stats.replayCapacity.toLocaleString());

        // HARDWARE
        this._setText('hp-gpu', stats.gpuName);
        this._setText('hp-cuda', stats.cuda ? "Active" : "Inactive");

        // TILES
        this._setText('metric-highest-tile', stats.currentMaxTile);
        this._setText('metric-highest-ever', stats.highestTileEver);
        this._setText('metric-avg-tile', stats.avgMaxTile.toFixed(1));

        // SUCCESS RATES
        this._setText('success-512', stats.success512.toFixed(2) + '%');
        this._setText('success-1024', stats.success1024.toFixed(2) + '%');
        this._setText('success-2048', stats.success2048.toFixed(2) + '%');

        // PROGRESS
        const mins = Math.floor(stats.elapsedTime / 60);
        const secs = stats.elapsedTime % 60;
        this._setText('metric-time', `${mins.toString().padStart(2,'0')}:${secs.toString().padStart(2,'0')}`);
        this._setText('metric-remaining', stats.episodesRemaining.toLocaleString());

        // Ensure we have initialized all chart arrays if they are missing
        if (!this._chartData.avgScores) {
            this._chartData = {
                scores: [], losses: [], avgScores: [], highestTiles: [],
                epsilons: [], gps: [], sps: [], avgRewards: [], labels: []
            };
        }

        // Push history arrays
        this._chartData.scores.push(stats.currentScore);
        this._chartData.losses.push(stats.loss);
        this._chartData.avgScores.push(stats.avgScore);
        this._chartData.highestTiles.push(stats.currentMaxTile);
        this._chartData.epsilons.push(stats.epsilon);
        this._chartData.gps.push(stats.gamesPerSecond);
        this._chartData.sps.push(stats.stepsPerSecond);
        this._chartData.gps.push(stats.gamesPerSecond);
        this._chartData.sps.push(stats.stepsPerSecond);
        this._chartData.labels.push(stats.episode);

        // Keep 500 history items max
        if (this._chartData.scores.length > 500) {
            Object.keys(this._chartData).forEach(k => {
                if (this._chartData[k]) this._chartData[k].shift();
            });
        }

        // Draw charts
        this._drawChart('c-score', this._chartData.scores, '#58a6ff');
        this._drawChart('c-loss', this._chartData.losses, '#f85149');
        this._drawChart('c-avg-score', this._chartData.avgScores, '#3fb950');
        this._drawChart('c-high-tile', this._chartData.highestTiles, '#d2a8ff');
        this._drawChart('c-eps', this._chartData.epsilons, '#8b949e');
        this._drawChart('c-gps', this._chartData.gps, '#e3b341');
        this._drawChart('c-sps', this._chartData.sps, '#f0883e');

        // Draw Distributions
        if (stats.tileDistribution) this._drawTileDistribution(stats.tileDistribution, stats.episode);
        if (stats.actionDistribution) this._drawActionDistribution(stats.actionDistribution);
        if (stats.rewards) this._updateRewardAnalysis(stats.rewards);
        if (stats.gameLengths) this._updateLengthAnalysis(stats.gameLengths);
    }

    // ========================================================
    // SIMPLE CANVAS CHART RENDERER
    // ========================================================
    _drawChart(canvasId, data, color) {
        const canvas = document.getElementById(canvasId);
        if (!canvas || data.length < 2) return;

        const ctx = canvas.getContext('2d');
        const w = canvas.width;
        const h = canvas.height;
        const padding = 10;

        ctx.clearRect(0, 0, w, h);

        const max = Math.max(...data) || 1;
        const min = Math.min(...data);
        const range = max - min || 1;

        // Grid lines
        ctx.strokeStyle = 'rgba(255,255,255,0.1)';
        ctx.lineWidth = 1;
        for (let i = 0; i < 4; i++) {
            const y = padding + (i / 3) * (h - 2 * padding);
            ctx.beginPath();
            ctx.moveTo(padding, y);
            ctx.lineTo(w - padding, y);
            ctx.stroke();
        }

        // Data line
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2;

        for (let i = 0; i < data.length; i++) {
            const x = padding + (i / (data.length - 1)) * (w - 2 * padding);
            const y = h - padding - ((data[i] - min) / range) * (h - 2 * padding);

            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.stroke();

        // Labels
        ctx.fillStyle = 'rgba(255,255,255,0.5)';
        ctx.font = '10px Inter, sans-serif';
        ctx.fillText(max.toFixed(1), padding, padding + 10);
        ctx.fillText(min.toFixed(1), padding, h - padding);
    }

    // ========================================================
    // TILE DISTRIBUTION BAR CHART
    // ========================================================
    _drawTileDistribution(dist, totalEpisodes) {
        const container = document.getElementById('dist-tiles');
        if (!container) return;

        const tiles = [16, 32, 64, 128, 256, 512, 1024, 2048];
        const maxCount = Math.max(...Object.values(dist), 1);

        container.innerHTML = tiles.map(tile => {
            const count = dist[tile] || 0;
            const pct = totalEpisodes > 0 ? ((count / totalEpisodes) * 100).toFixed(1) : 0;
            const barWidth = Math.max(0, (count / maxCount) * 100);
            return `
                <div class="ml-dist-row">
                    <span class="ml-dist-label">${tile}</span>
                    <div class="ml-dist-bar-container">
                        <div class="ml-dist-bar" style="width:${barWidth}%"></div>
                    </div>
                    <span class="ml-dist-pct">${pct}%</span>
                </div>
            `;
        }).join('');
    }

    _drawActionDistribution(actions) {
        const container = document.getElementById('dist-actions');
        if (!container) return;
        const total = Object.values(actions).reduce((a, b) => a + b, 0) || 1;
        const maxCount = Math.max(...Object.values(actions), 1);

        container.innerHTML = Object.entries(actions).map(([action, count]) => {
            const pct = ((count / total) * 100).toFixed(1);
            const barWidth = (count / maxCount) * 100;
            return `
                <div class="ml-dist-row">
                    <span class="ml-dist-label" style="width:50px">${action}</span>
                    <div class="ml-dist-bar-container">
                        <div class="ml-dist-bar" style="width:${barWidth}%; background:linear-gradient(90deg, #d2a8ff, #a371f7)"></div>
                    </div>
                    <span class="ml-dist-pct">${pct}%</span>
                </div>
            `;
        }).join('');
    }

    _updateRewardAnalysis(r) {
        const c = document.getElementById('dist-rewards');
        if (!c) return;
        const avg = r.count > 0 ? (r.sum / r.count).toFixed(2) : 0;
        const variance = r.count > 0 ? ((r.sumSq / r.count) - (avg * avg)).toFixed(2) : 0;
        c.innerHTML = `
            <div class="ml-eval-item"><span>Average Reward</span><span>${avg}</span></div>
            <div class="ml-eval-item"><span>Max Reward</span><span>${r.max === -Infinity ? 0 : r.max.toFixed(2)}</span></div>
            <div class="ml-eval-item"><span>Min Reward</span><span>${r.min === Infinity ? 0 : r.min.toFixed(2)}</span></div>
            <div class="ml-eval-item"><span>Variance</span><span>${variance}</span></div>
        `;
    }

    _updateLengthAnalysis(l) {
        const c = document.getElementById('dist-lengths');
        if (!c) return;
        const avg = l.count > 0 ? Math.round(l.total / l.count) : 0;
        c.innerHTML = `
            <div class="ml-eval-item"><span>Average Moves</span><span>${avg}</span></div>
            <div class="ml-eval-item"><span>Longest Game</span><span>${l.max}</span></div>
            <div class="ml-eval-item"><span>Shortest Game</span><span>${l.min === Infinity ? 0 : l.min}</span></div>
            <div class="ml-eval-item"><span>Current Game</span><span>${l.current}</span></div>
        `;
    }

    // ========================================================
    // SHOW EVALUATION RESULTS
    // ========================================================
    showEvalResults(results) {
        const container = document.getElementById('eval-metrics');
        if (!container) return;

        const r = results;
        container.innerHTML = `
            <div class="ml-eval-item"><span>Avg Eval Score</span><span>${Math.round(r.avgScore)}</span></div>
            <div class="ml-eval-item"><span>Best Eval Score</span><span>${r.bestScore}</span></div>
            <div class="ml-eval-item"><span>Avg Highest Tile</span><span>${Math.round(r.avgHighestTile || 0)}</span></div>
            <div class="ml-eval-item"><span>Highest Tile Ever</span><span>${r.highestTile}</span></div>
            <div class="ml-eval-item"><span>2048 Reached</span><span>${r.tileDistribution[2048] || 0}x</span></div>
            <div class="ml-eval-item"><span>1024 Reached</span><span>${r.tileDistribution[1024] || 0}x</span></div>
            <div class="ml-eval-item"><span>512 Reached</span><span>${r.tileDistribution[512] || 0}x</span></div>
            <div class="ml-eval-item"><span>Success Rate</span><span>${(((r.tileDistribution[2048] || 0) / r.scores.length) * 100).toFixed(1)}%</span></div>
        `;
    }

    // ========================================================
    // LOG
    // ========================================================
    log(message) {
        const logArea = document.getElementById('training-log');
        if (!logArea) return;

        const entry = document.createElement('div');
        entry.className = 'log-entry';
        const time = new Date().toLocaleTimeString();
        entry.textContent = `[${time}] ${message}`;
        logArea.prepend(entry);

        // Keep last 50 log entries
        while (logArea.children.length > 50) {
            logArea.removeChild(logArea.lastChild);
        }
    }

    // ========================================================
    // BUTTON STATE
    // ========================================================
    setTrainingState(isRunning) {
        const startBtn = document.getElementById('btn-start-training');
        const pauseBtn = document.getElementById('btn-pause-training');
        const stopBtn = document.getElementById('btn-stop-training');

        if (startBtn) startBtn.disabled = isRunning;
        if (pauseBtn) pauseBtn.disabled = !isRunning;
        if (stopBtn) stopBtn.disabled = !isRunning;
    }

    setBackend(name) {
        this._setText('metric-backend', name);
    }

    // ========================================================
    // HELPERS
    // ========================================================
    _setText(id, value) {
        const el = document.getElementById(id);
        if (el) el.textContent = value;
    }
}
