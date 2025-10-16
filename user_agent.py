import numpy as np
from omok import OmokState

MAX_DEPTH = 2

def act(state: OmokState):
    for threat_len in [4, 3]:
        opponent_threat = find_threat_block(state, threat_length=threat_len)
        if opponent_threat:
            return opponent_threat

    best_score = -float('inf')
    best_move = None

    try:
        for move in get_candidate_moves(state):
            new_state = simulate_move(state, move, 1)
            score = alpha_beta(new_state, MAX_DEPTH - 1, -float('inf'), float('inf'), False)
            if score > best_score:
                best_score = score
                best_move = move

    except Exception as e:
        pass

    return best_move if best_move else safe_backup(state)

def find_threat_block(state: OmokState, threat_length=4):
    board = state.game_board
    size = state.board_size
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]

    for y in range(size):
        for x in range(size):
            for dy, dx in directions:
                line = []
                empty_positions = []
                count = 0
                positions = []

                for i in range(5):
                    ny = y + dy * i
                    nx = x + dx * i
                    if 0 <= ny < size and 0 <= nx < size:
                        val = board[ny, nx]
                        positions.append((ny, nx))
                        line.append(val)
                        if val == -1:
                            count += 1
                        elif val == 0:
                            empty_positions.append((ny, nx))
                        else:
                            break
                    else:
                        break

                if len(line) != 5 or count != threat_length:
                    continue

                py, px = y - dy, x - dx
                qy, qx = y + dy * 5, x + dx * 5

                left_blocked = (0 <= py < size and 0 <= px < size and board[py, px] == 1) or not (0 <= py < size and 0 <= px < size)
                right_blocked = (0 <= qy < size and 0 <= qx < size and board[qy, qx] == 1) or not (0 <= qy < size and 0 <= qx < size)

                if threat_length == 3 and (left_blocked or right_blocked):
                    continue

                for pos in empty_positions:
                    for ddy, ddx in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,1),(-1,1),(1,-1)]:
                        ny, nx = pos[0] + ddy, pos[1] + ddx
                        if 0 <= ny < size and 0 <= nx < size and board[ny, nx] == -1:
                            return pos

    return None

def alpha_beta(state: OmokState, depth, alpha, beta, maximizing_player):
    status = state.check_status()
    if depth == 0 or status is not None:
        return evaluate(state)

    player = 1 if maximizing_player else -1
    candidates = get_candidate_moves(state)

    if maximizing_player:
        value = -float('inf')
        for move in candidates:
            child = simulate_move(state, move, player)
            value = max(value, alpha_beta(child, depth - 1, alpha, beta, False))
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return value
    else:
        value = float('inf')
        for move in candidates:
            child = simulate_move(state, move, player)
            value = min(value, alpha_beta(child, depth - 1, alpha, beta, True))
            beta = min(beta, value)
            if beta <= alpha:
                break
        return value

def get_candidate_moves(state: OmokState):
    board = state.game_board
    size = state.board_size
    candidates = set()
    threshold = 2

    for y in range(size):
        for x in range(size):
            if board[y, x] == 0:
                neighbor_count = 0
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < size and 0 <= nx < size and board[ny, nx] != 0:
                            neighbor_count += 1
                if neighbor_count >= threshold:
                    candidates.add((y, x))

    if not candidates:
        center = size // 2
        if board[center, center] == 0:
            candidates.add((center, center))
        else:
            for r in range(1, size):
                for dy in [-r, 0, r]:
                    for dx in [-r, 0, r]:
                        ny, nx = center + dy, center + dx
                        if 0 <= ny < size and 0 <= nx < size and board[ny, nx] == 0:
                            candidates.add((ny, nx))
                if candidates:
                    break

    return list(candidates)

def simulate_move(state: OmokState, move, player):
    y, x = move
    new_state = OmokState(np.copy(state.game_board))
    new_state.turn = player
    new_state.num_stones = state.num_stones
    new_state.history = state.history[:]
    new_state.update(x, y)
    return new_state

def evaluate(state: OmokState):
    score = 0
    board = state.game_board
    size = state.board_size
    directions = [(1, 0), (0, 1), (1, 1), (1, -1)]

    for y in range(size):
        for x in range(size):
            for dy, dx in directions:
                line = []
                for i in range(5):
                    ny, nx = y + dy * i, x + dx * i
                    if 0 <= ny < size and 0 <= nx < size:
                        line.append(board[ny, nx])
                    else:
                        break
                if len(line) == 5:
                    score += evaluate_line(line)

    return score

def evaluate_line(line):
    if line.count(1) == 5:
        return 100000
    if line.count(-1) == 5:
        return -100000
    if line.count(1) == 4 and line.count(0) == 1:
        return 15000
    if line.count(-1) == 4 and line.count(0) == 1:
        return -50000
    if line.count(1) == 3 and line.count(0) == 2:
        return 3000
    if line.count(-1) == 3 and line.count(0) == 2:
        return -25000
    return 0

def safe_backup(state: OmokState):
    board = state.game_board
    center = state.board_size // 2
    if board[center, center] == 0:
        return (center, center)

    for r in range(1, state.board_size):
        for dy in [-r, 0, r]:
            for dx in [-r, 0, r]:
                y = center + dy
                x = center + dx
                if 0 <= y < state.board_size and 0 <= x < state.board_size:
                    if board[y, x] == 0:
                        return (y, x)
    for y in range(state.board_size):
        for x in range(state.board_size):
            if board[y, x] == 0:
                return (y, x)
