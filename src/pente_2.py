import numpy as np
from mcts import State
from numba import jit
from numba import int8, void


class Pente(State):
    M = 11
    N = M
    N_PLAYERS = 2
    EXTRA_SIZE = N_PLAYERS + 2
    SYMBOL_MINIMIZING = "\u25CB"
    SYMBOL_MAXIMIZING = "\u25CF"
    SYMBOLS_TOP_LEFT = [SYMBOL_MINIMIZING, "\u250C", SYMBOL_MAXIMIZING]
    SYMBOLS_TOP_MIDDLE = [SYMBOL_MINIMIZING, "\u252C", SYMBOL_MAXIMIZING]
    SYMBOLS_TOP_RIGHT = [SYMBOL_MINIMIZING, "\u2510", SYMBOL_MAXIMIZING]
    SYMBOLS_MIDDLE_LEFT = [SYMBOL_MINIMIZING, "\u251C", SYMBOL_MAXIMIZING]
    SYMBOLS_MIDDLE_MIDDLE = [SYMBOL_MINIMIZING, "\u253C", SYMBOL_MAXIMIZING]
    SYMBOLS_MIDDLE_RIGHT = [SYMBOL_MINIMIZING, "\u2524", SYMBOL_MAXIMIZING]
    SYMBOLS_BOTTOM_LEFT = [SYMBOL_MINIMIZING, "\u2514", SYMBOL_MAXIMIZING]
    SYMBOLS_BOTTOM_MIDDLE = [SYMBOL_MINIMIZING, "\u2534", SYMBOL_MAXIMIZING]
    SYMBOLS_BOTTOM_RIGHT = [SYMBOL_MINIMIZING, "\u2518", SYMBOL_MAXIMIZING]
    ALPHABET = ["A","B","C","D","E","F","G","H","J","K","L","M","N","O","P","Q","R","S","T"]
    
    def __init__(self, parent=None):
        super().__init__(parent)
        if self.parent:
            self.board = np.copy(self.parent.board)
            self.extra = np.copy(self.parent.extra)
        else:
            self.board = np.zeros((Pente.M, Pente.N), dtype=np.int8)
            self.extra = np.zeros(Pente.EXTRA_SIZE, dtype=np.int8)
    
    @staticmethod
    def class_repr():
        return f"{Pente.__name__}_{Pente.M}x{Pente.N}"
            
    def __str__(self):
        s = "  "
        for j in range(Pente.N):
            s += Pente.ALPHABET[j]
        s += "\n"
        for i in range(Pente.M, 0, -1):
            s += str(i).rjust(2)
            if i == Pente.M:
                s += Pente.SYMBOLS_TOP_LEFT[self.board[i - 1, 0] + 1]
                for j in range(1, Pente.N - 1):
                    s += Pente.SYMBOLS_TOP_MIDDLE[self.board[i - 1, j] + 1]
                s += Pente.SYMBOLS_TOP_RIGHT[self.board[i - 1, Pente.N - 1] + 1]
            elif i == 1:
                s += Pente.SYMBOLS_BOTTOM_LEFT[self.board[i - 1, 0] + 1]
                for j in range(1, Pente.N - 1):
                    s += Pente.SYMBOLS_BOTTOM_MIDDLE[self.board[i - 1, j] + 1]
                s += Pente.SYMBOLS_BOTTOM_RIGHT[self.board[i - 1, Pente.N - 1] + 1]
            else:
                s += Pente.SYMBOLS_MIDDLE_LEFT[self.board[i - 1, 0] + 1]
                for j in range(1, Pente.N - 1):
                    s += Pente.SYMBOLS_MIDDLE_MIDDLE[self.board[i - 1, j] + 1]
                s += Pente.SYMBOLS_MIDDLE_RIGHT[self.board[i - 1, Pente.N - 1] + 1]
            s += str(i).ljust(2)
            s += "\n"
        s += "  "
        for j in range(Pente.N):
            s += Pente.ALPHABET[j]
        s += "\n"
        s += f"{Pente.SYMBOL_MINIMIZING} x {self.extra[2]}   {Pente.SYMBOL_MAXIMIZING} x {self.extra[0]}".rjust(18)
        return s

    def take_action_job(self, action_index):
        i, j = Pente.action_index_to_coordinates(action_index)
        if self.extra[1] < 3:
            if self.turn == 1:
                center_i, center_j = Pente.center_coordinates()
                if self.extra[1] == 0:
                    if not (i == center_i and j == center_j):
                        return False
                    else:
                        self.extra[1] = 1
                else:
                    if center_i + 3 > i > center_i - 3 and center_j + 3 > j > center_j - 3:
                        return False
                    else:
                        if i < 0 or i >= Pente.M or j < 0 or j >= Pente.N:
                            return False
                        if self.board[i, j] != 0:
                            return False
                        self.extra[1] = 3
            else:
                if i < 0 or i >= Pente.M or j < 0 or j >= Pente.N:
                    return False
                if self.board[i, j] != 0:
                    return False
                self.extra[1] = 2
        else:
            if i < 0 or i >= Pente.M or j < 0 or j >= Pente.N:
                return False
            if self.board[i, j] != 0:
                return False

            if True:
                Pente.handle_captures_job_numba_jit(Pente.M, Pente.N, self.turn, i, j, self.board, self.extra)
            else:
                current_token = self.turn
                opponent_token = -current_token
                captures = 0
                if i >= 3 and self.board[i - 3, j] == current_token and self.board[i - 1, j] == self.board[i - 2, j] == opponent_token:
                    captures += 2
                    self.board[i - 2:i, j] = 0
                if i < Pente.M - 3 and self.board[i + 3, j] == current_token and self.board[i + 1, j] == self.board[i + 2, j] == opponent_token:
                    captures += 2
                    self.board[i + 1:i + 3, j] = 0
                if j >= 3 and self.board[i, j - 3] == current_token and self.board[i, j - 1] == self.board[i, j - 2] == opponent_token:
                    captures += 2
                    self.board[i, j - 2:j] = 0
                if j < Pente.N - 3 and self.board[i, j + 3] == current_token and self.board[i, j + 1] == self.board[i, j + 2] == opponent_token:
                    captures += 2
                    self.board[i, j + 1:j + 3] = 0
                if i >= 3 and j < Pente.N - 3 and self.board[i - 3, j + 3] == current_token and self.board[i - 1, j + 1] == self.board[i - 2, j + 2] == opponent_token:
                    captures += 2
                    self.board[i - 1, j + 1] = 0
                    self.board[i - 2, j + 2] = 0
                if i < Pente.M - 3 and j >= 3 and self.board[i + 3, j - 3] == current_token and self.board[i + 1, j - 1] == self.board[i + 2, j - 2] == opponent_token:
                    captures += 2
                    self.board[i + 1, j - 1] = 0
                    self.board[i + 2, j - 2] = 0
                if i >= 3 and j >= 3 and self.board[i - 3, j - 3] == current_token and self.board[i - 1, j - 1] == self.board[i - 2, j - 2] == opponent_token:
                    captures += 2
                    self.board[i - 1, j - 1] = 0
                    self.board[i - 2, j - 2] = 0
                if i < Pente.M - 3 and j < Pente.N - 3 and self.board[i + 3, j + 3] == current_token and self.board[i + 1, j + 1] == self.board[i + 2, j + 2] == opponent_token:
                    captures += 2
                    self.board[i + 1, j + 1] = 0
                    self.board[i + 2, j + 2] = 0

                self.extra[current_token + 1] += captures

        self.board[i, j] = self.turn
        self.turn *= -1
        return True

    @staticmethod
    @jit(void(int8, int8, int8, int8, int8, int8[:, :], int8[:]), nopython=True, cache=True)
    def handle_captures_job_numba_jit(M, N, turn, i, j, board, extra):
        current_token = turn
        opponent_token = -current_token

        captures = 0
        if i >= 3 and board[i - 3, j] == current_token and board[i - 1, j] == board[
            i - 2, j] == opponent_token:
            captures += 2
            board[i - 2:i, j] = 0
        if i < M - 3 and board[i + 3, j] == current_token and board[i + 1, j] == board[
            i + 2, j] == opponent_token:
            captures += 2
            board[i + 1:i + 3, j] = 0
        if j >= 3 and board[i, j - 3] == current_token and board[i, j - 1] == board[
            i, j - 2] == opponent_token:
            captures += 2
            board[i, j - 2:j] = 0
        if j < N - 3 and board[i, j + 3] == current_token and board[i, j + 1] == board[
            i, j + 2] == opponent_token:
            captures += 2
            board[i, j + 1:j + 3] = 0
        if i >= 3 and j < N - 3 and board[i - 3, j + 3] == current_token and board[i - 1, j + 1] == \
                board[i - 2, j + 2] == opponent_token:
            captures += 2
            board[i - 1, j + 1] = 0
            board[i - 2, j + 2] = 0
        if i < M - 3 and j >= 3 and board[i + 3, j - 3] == current_token and board[i + 1, j - 1] == \
                board[i + 2, j - 2] == opponent_token:
            captures += 2
            board[i + 1, j - 1] = 0
            board[i + 2, j - 2] = 0
        if i >= 3 and j >= 3 and board[i - 3, j - 3] == current_token and board[i - 1, j - 1] == board[
            i - 2, j - 2] == opponent_token:
            captures += 2
            board[i - 1, j - 1] = 0
            board[i - 2, j - 2] = 0
        if i < M - 3 and j < N - 3 and board[i + 3, j + 3] == current_token and board[
            i + 1, j + 1] == board[i + 2, j + 2] == opponent_token:
            captures += 2
            board[i + 1, j + 1] = 0
            board[i + 2, j + 2] = 0

        if captures > 0:
            extra[current_token + 1] += captures
            extra[3] = 1
        else:
            extra[3] = 0

    def compute_outcome_job(self):
        i, j = Pente.action_index_to_coordinates(self.last_action_index)

        if True:
            numba_outcome = Pente.compute_outcome_job_numba_jit(Pente.M, Pente.N, self.turn, i, j, self.board, self.extra)
            if numba_outcome != 0:
                return numba_outcome
        else:
            last_token = -self.turn
            total = 0
            for k in range(1, 5):
                if i - k < 0 or self.board[i - k, j] != last_token:
                    break
                total += 1
            for k in range(1, 5):
                if i + k >= Pente.M or self.board[i + k, j] != last_token:
                    break
                total += 1
            if total >= 4:
                return last_token
            total = 0
            for k in range(1, 5):
                if j + k >= Pente.N or self.board[i, j + k] != last_token:
                    break
                total += 1
            for k in range(1, 5):
                if j - k < 0 or self.board[i, j - k] != last_token:
                    break
                total += 1
            if total >= 4:
                return last_token
            total = 0
            for k in range(1, 5):
                if i - k < 0 or j + k >= Pente.N or self.board[i - k, j + k] != last_token:
                    break
                total += 1
            for k in range(1, 5):
                if i + k >= Pente.M or j - k < 0 or self.board[i + k, j - k] != last_token:
                    break
                total += 1
            if total >= 4:
                return last_token
            total = 0
            for k in range(1, 5):
                if i - k < 0 or j - k < 0 or self.board[i - k, j - k] != last_token:
                    break
                total += 1
            for k in range(1, 5):
                if i + k >= Pente.M or j + k >= Pente.N or self.board[i + k, j + k] != last_token:
                    break
                total += 1
            if total >= 4:
                return last_token

            if self.extra[last_token + 1] >= 10:
                return last_token

        if np.sum(self.board == 0) == 0:
            return 0
        return None

    @staticmethod
    @jit(int8(int8, int8, int8, int8, int8, int8[:, :], int8[:]), nopython=True, cache=True)
    def compute_outcome_job_numba_jit(M, N, turn, i, j, board, extra):
        last_token = -turn

        total = 0
        for k in range(1, 5):
            if i - k < 0 or board[i - k, j] != last_token:
                break
            total += 1
        for k in range(1, 5):
            if i + k >= M or board[i + k, j] != last_token:
                break
            total += 1
        if total >= 4:
            return last_token
        total = 0
        for k in range(1, 5):
            if j + k >= N or board[i, j + k] != last_token:
                break
            total += 1
        for k in range(1, 5):
            if j - k < 0 or board[i, j - k] != last_token:
                break
            total += 1
        if total >= 4:
            return last_token
        total = 0
        for k in range(1, 5):
            if i - k < 0 or j + k >= N or board[i - k, j + k] != last_token:
                break
            total += 1
        for k in range(1, 5):
            if i + k >= M or j - k < 0 or board[i + k, j - k] != last_token:
                break
            total += 1
        if total >= 4:
            return last_token
        total = 0
        for k in range(1, 5):
            if i - k < 0 or j - k < 0 or board[i - k, j - k] != last_token:
                break
            total += 1
        for k in range(1, 5):
            if i + k >= M or j + k >= N or board[i + k, j + k] != last_token:
                break
            total += 1
        if total >= 4:
            return last_token

        if extra[last_token + 1] >= 10:
            return last_token

        return 0


    def take_random_action_playout(self):
        if self.extra[1] > 2 or self.extra[1] == 1:
            indexes = np.where(np.ravel(self.board) == 0)[0]
            action_index = np.random.choice(indexes)
        elif self.extra[1] == 2:
            indexes_empty = np.where(np.ravel(self.board) == 0)[0]
            center_i, center_j = Pente.center_coordinates()
            index_forbidden_min = center_i * Pente.N + center_j - 2 - 2 * Pente.M
            indexes_forbidden = []
            for i in range(5):
                i_start = index_forbidden_min + Pente.M * i
                indexes_forbidden.extend(range(i_start,i_start+6))
            indexes = np.setdiff1d(indexes_empty,indexes_forbidden)
            action_index = np.random.choice(indexes)
        else:
            action_index = Pente.N//2 * Pente.N + Pente.N//2

        child = self.take_action(action_index)
        return child


    def get_board(self):
        return self.board

    def get_extra_info(self):
        return self.extra

    @staticmethod
    def action_name_to_index(action_name):
        letter = action_name.upper()[0]
        j = Pente.ALPHABET.index(letter)
        i = int(action_name[1:]) - 1
        return i * Pente.N + j

    @staticmethod
    def center_coordinates():
        i = Pente.M // 2
        j = Pente.N // 2
        return i, j

    @staticmethod
    def action_index_to_coordinates(action_index):
        i = action_index // Pente.N
        j = action_index % Pente.N
        return i, j

    @staticmethod
    def action_index_to_name(action_index):
        i, j = Pente.action_index_to_coordinates(action_index)
        return f"{Pente.ALPHABET[j]}{i + 1}"

    @staticmethod
    def get_board_shape():
        return Pente.M, Pente.N

    @staticmethod
    def get_extra_info_memory():
        return Pente.EXTRA_SIZE

    @staticmethod
    def get_max_actions():
        return Pente.M * Pente.N - 1