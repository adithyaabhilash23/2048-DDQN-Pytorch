import random
import numpy as np
import copy

# Move directions
UP = 0
DOWN = 1
LEFT = 2
RIGHT = 3

# Heuristic weights for snake order (bottom-right highest)
SNAKE_MATRIX = np.array([
    [ 2**0,  2**1,  2**2,  2**3 ],
    [ 2**7,  2**6,  2**5,  2**4 ],
    [ 2**8,  2**9, 2**10, 2**11 ],
    [2**15, 2**14, 2**13, 2**12 ]
], dtype=np.float32)

class Game2048Env:
    def __init__(self):
        self.board = np.zeros((4, 4), dtype=np.int32)
        self.score = 0
        self.done = False
        self.reset()

    def reset(self):
        self.board.fill(0)
        self.score = 0
        self.done = False
        self.add_tile()
        self.add_tile()
        return self.get_state()

    def add_tile(self):
        empty_cells = np.argwhere(self.board == 0)
        if len(empty_cells) > 0:
            cell = random.choice(empty_cells)
            self.board[cell[0], cell[1]] = 2 if random.random() < 0.9 else 4

    def get_state(self):
        # State: log2(tile) normalized to [0, 1] (assuming max tile 65536 -> log2 is 16)
        state = np.zeros((4, 4), dtype=np.float32)
        mask = self.board > 0
        state[mask] = np.log2(self.board[mask]) / 16.0
        return state.flatten()

    def step(self, action):
        if self.done:
            return self.get_state(), 0, True, {}

        old_board = self.board.copy()
        old_score = self.score
        old_empty = len(np.argwhere(old_board == 0))
        old_max = np.max(old_board)

        moved = self._move(action)

        if not moved:
            # Invalid move
            return self.get_state(), -5.0, self.done, {"moved": False}

        self.add_tile()
        self.done = not self._can_move()

        # Compute structured rewards
        reward = self._compute_reward(old_board, old_score, old_empty, old_max, action)

        return self.get_state(), reward, self.done, {"moved": True}

    def _move(self, action):
        moved = False
        board = self.board
        
        # Helper to compress and merge a 1D array
        def compress_merge(line):
            new_line = [x for x in line if x != 0]
            score_gain = 0
            merged = []
            skip = False
            for i in range(len(new_line)):
                if skip:
                    skip = False
                    continue
                if i + 1 < len(new_line) and new_line[i] == new_line[i+1]:
                    val = new_line[i] * 2
                    merged.append(val)
                    score_gain += val
                    skip = True
                else:
                    merged.append(new_line[i])
            while len(merged) < 4:
                merged.append(0)
            return merged, score_gain

        if action == UP:
            for c in range(4):
                col, gain = compress_merge(board[:, c])
                if not np.array_equal(board[:, c], col):
                    moved = True
                board[:, c] = col
                self.score += gain
        elif action == DOWN:
            for c in range(4):
                col, gain = compress_merge(board[::-1, c])
                col.reverse()
                if not np.array_equal(board[:, c], col):
                    moved = True
                board[:, c] = col
                self.score += gain
        elif action == LEFT:
            for r in range(4):
                row, gain = compress_merge(board[r, :])
                if not np.array_equal(board[r, :], row):
                    moved = True
                board[r, :] = row
                self.score += gain
        elif action == RIGHT:
            for r in range(4):
                row, gain = compress_merge(board[r, ::-1])
                row.reverse()
                if not np.array_equal(board[r, :], row):
                    moved = True
                board[r, :] = row
                self.score += gain

        return moved

    def _can_move(self):
        if len(np.argwhere(self.board == 0)) > 0:
            return True
        for r in range(4):
            for c in range(4):
                val = self.board[r, c]
                if r < 3 and self.board[r+1, c] == val: return True
                if c < 3 and self.board[r, c+1] == val: return True
        return False

    def _compute_reward(self, old_board, old_score, old_empty, old_max, action):
        reward = 0.0
        
        # 1. Merge score increases
        score_gain = self.score - old_score
        if score_gain > 0:
            reward += score_gain * 0.1

        # 2. Highest tile reward
        new_max = np.max(self.board)
        if new_max > old_max:
            reward += np.sqrt(new_max) * 8.0

        # 3. Empty cells reward
        new_empty = len(np.argwhere(self.board == 0))
        reward += (new_empty - old_empty) * 2.0

        # 4. Corner preference (bottom-right)
        max_pos = np.unravel_index(np.argmax(self.board), self.board.shape)
        if max_pos == (3, 3):
            reward += 5.0
        else:
            old_max_pos = np.unravel_index(np.argmax(old_board), old_board.shape)
            if old_max_pos == (3, 3):
                reward -= 10.0 # Penalty for moving max tile out of corner

        # 5. UP move penalty
        if action == UP:
            reward -= 0.1

        # 6. Game over penalty
        if self.done:
            reward -= 100.0

        # --- DISABLED EXPERIMENTAL REWARDS ---
        
        # # Snake ordering reward
        # snake_score = np.sum(self.board * SNAKE_MATRIX)
        # old_snake_score = np.sum(old_board * SNAKE_MATRIX)
        # if snake_score > old_snake_score:
        #     reward += 0.5

        # # Monotonicity reward & Smoothness
        # # Simplified: we just use log2 for smoothness/monotonicity comparisons
        # log_board = np.zeros_like(self.board, dtype=np.float32)
        # mask = self.board > 0
        # log_board[mask] = np.log2(self.board[mask])

        # smoothness = 0
        # for r in range(4):
        #     for c in range(4):
        #         if log_board[r, c] > 0:
        #             if r < 3 and log_board[r+1, c] > 0:
        #                 smoothness -= abs(log_board[r, c] - log_board[r+1, c])
        #             if c < 3 and log_board[r, c+1] > 0:
        #                 smoothness -= abs(log_board[r, c] - log_board[r, c+1])
        # 
        # # Reward improvement in smoothness
        # reward += (smoothness * 0.05) 

        return reward

    def get_valid_actions(self):
        valid = []
        for a in [UP, DOWN, LEFT, RIGHT]:
            env_copy = Game2048Env()
            env_copy.board = self.board.copy()
            env_copy.score = self.score
            if env_copy._move(a):
                valid.append(a)
        return valid
