import numpy as np
import json

class Mancala(object):

    def __init__(self, num_stones=4):
        #board_layout = [4, 4, 4, 4, 4, 4, 0, 4, 4, 4, 4, 4, 4, 0]
        self.num_stones = num_stones
        self.p1_home = 6
        self.p2_home = 13
        board_layout = [ self.num_stones for _ in range(14) ]
        board_layout[6] = 0
        board_layout[13] = 0
        self.board = np.array(board_layout, dtype=np.int8)
        self.turn = 1 # 1 is player 1. -1 is player 2
        self.move_number = 0
        self.last_move = None
        self.game_over = False

        # None is game onging
        # 1 is player 1 
        # -1 is player 2
        # 0 is draw
        self.winner = None

    def reset(self):
        self.p1_home = 6
        self.p2_home = 13
        #board_layout = [0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 2, 0, 0, 1] # checking for leaf nodes
        #board_layout = [0,0,0,1,0,0,20,1,0,4,1,0,0,21] # great for testing backprop
        #board_layout = [2,0,4,0,0,1,18,1,0,1,0,0,1,20] # great for testing backprop
        board_layout = [ self.num_stones for _ in range(14) ]
        board_layout[6] = 0
        board_layout[13] = 0
        self.board = np.array(board_layout, dtype=np.int8)
        self.turn = 1 # 1 is player 1. -1 is player 2
        self.move_number = 0
        self.last_move = None
        self.game_over = False

        # None is game onging
        # 1 is player 1 
        # -1 is player 2
        # 0 is draw
        self.winner = None
        return self.make_state()

    def make_state(self):
        if self.p1_turn() or self.game_over:
            # return board from the perspective of player 1
            return self.board, self.turn, self.game_over, self.winner
        return np.append(self.board[7:], self.board[:7], axis=0), self.turn, self.game_over, self.winner

    def print_winner(self):
        if self.winner == 1:
            print('winner is player 1!')
        elif self.winner == - 1:
            print('winner is player 2!')
        elif self.winner == 0:
            print('draw!')
        else:
            print('game is not over!')

    def serialize_state(self):
        state = json.dumps(
            [ self.board.tolist(), self.game_over, self.winner, self.move_number, self.turn ],
        )
        return state

    def load_state(self, state, turn=1):
        """
        Load states that aren't complete yet
        """
        self.winner = None
        self.game_over = False
        self.turn = turn
        if turn == 1:
            self.board = np.array(state, dtype=np.int8)
        else:
            self.board = np.append(state[7:], state[:7], axis=0)

    def deserialize_state(self, encoded_str):
        state = json.loads(encoded_str)
        self.board = np.array(state[0])
        self.game_over = state[1]
        self.winner = state[2]
        self.move_number = state[3]
        self.turn = state[4]

    def nn_input(self):
        p1_b_copy = self.board.copy()
        p2_b_copy = self.board.copy()
        p1_b_copy[7:] = 0
        p2_b_copy[:7] = 0
        if self.p1_turn():
            return np.vstack((p1_b_copy, p2_b_copy)).reshape((1,2,14))
        return np.vstack((p2_b_copy, p1_b_copy)).reshape((1,2,14))

    def p1_turn(self):
        return self.turn == 1

    def _opposite_side(self, position):
        """ Returns the opposite side index of the provided position """
        mapping = {
            0 : 12,
            1 : 11,
            2 : 10,
            3 : 9,
            4 : 8,
            5 : 7,
            6 : 13,
            13 : 6,
            12 : 0,
            11 : 1,
            10 : 2,
            9 : 3,
            8 : 4,
            7 : 5
        }
        return mapping[position]

    def _in_opposing_players_base(self, position): 
        if self.p1_turn() and position > 6 and position < 13:
            return True
        elif not self.p1_turn() and position > -1 and position < 6:
            return True
            
        return False

    def actions(self, vector=False):
        v = np.array(self.board > 0, dtype=int)
        if self.p1_turn():
            sub_array = v[:6]
        else:
            sub_array = v[7:-1]

        if vector:
            return sub_array
        tmp = np.argwhere(sub_array) + 1
        return tmp.reshape(len(tmp))
        

    def step(self, move, exit_on_bad_move=False):
        """ Select a bowl and make the move.

        Args:
            Move (int): 1-6 corresponding to the bowl position 
                orienting the board to the current player's turn
        Returns:
            None if the game is still going
                otherwise,
            winner(int) if the game is over
        """
        assert move >= 1 and move < 7
        assert not self.game_over
        
        # get home index and opposing player home
        home_index = self.p1_home if self.p1_turn() else self.p2_home
        opposing_home_index = self._opposite_side(home_index)
        go_again = False
        
        index_chosen = move - 1 if self.p1_turn() else move + 6
        if self.board[index_chosen] == 0:
            if exit_on_bad_move:
                print(self.render())
                print('bad move', move, index_chosen)
                exit(1)
            return self.make_state()

        num_beans = self.board[index_chosen] # num beans to distribute
        self.board[index_chosen] = 0
        remaining_beans = num_beans
        iter_index = index_chosen
        while remaining_beans:
            iter_index = (iter_index + 1) % 14
            if iter_index != opposing_home_index:
                remaining_beans-=1
                self.board[iter_index] += 1
        turn_end_index = iter_index

        if turn_end_index == home_index:
            go_again = True

        # check if stealing should happen
        if turn_end_index != self.p1_home and turn_end_index != self.p2_home \
            and self.board[turn_end_index] == 1 \
            and not self._in_opposing_players_base(turn_end_index):
            opposing_index = self._opposite_side(turn_end_index)
            self.board[turn_end_index] = 0
            self.board[home_index] += self.board[opposing_index] + 1
            self.board[opposing_index] = 0

        self.last_move = move
        self.move_number += 1

        # check if the game is over
        if np.count_nonzero(self.board[:6]) == 0 or np.count_nonzero(self.board[7:-1]) == 0:
            self.board[self.p1_home] += np.sum(self.board[:6])
            self.board[self.p2_home] += np.sum(self.board[7:-1])
            self.board[:6] = 0
            self.board[7:-1] = 0
            self.game_over = True
            p1_points = self.board[self.p1_home]
            p2_points = self.board[self.p2_home]
            if p1_points == p2_points:
                self.winner = 0
            elif p1_points > p2_points:
                self.winner = 1
            else:
                self.winner = -1
        if not go_again and not self.game_over:
            self.turn *= -1

        return self.make_state()
        

    def render(self):
        """ Print board state in a pretty format """
        print('----------------------')
        if self.game_over:
            print('Game over!') 
        print('Player', "1's" if self.p1_turn() else "2's", "turn")
        print('Moves made:', self.move_number)
        print('Last move:', self.last_move)
        print()
        print('        ' + str(self.board[12:6:-1]))
        print(self.board[13], '                          ', self.board[6])
        print('        ' + str(self.board[:6]))
        print()
        print('----------------------\n')
        print()
