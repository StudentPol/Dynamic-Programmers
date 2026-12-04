# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

import random
import contest.util as util

from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --red_opts and --blue_opts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########

class ReflexCaptureAgent(CaptureAgent):
    """
    A base class for reflex agents that choose score-maximizing actions
    """

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        CaptureAgent.register_initial_state(self, game_state)

        # CODE: the border cells of our half (food is scored when we reach one of them)
        walls = game_state.get_walls()
        self.home_x = walls.width // 2 - 1 if self.red else walls.width // 2
        self.boundary = [(self.home_x, y) for y in range(walls.height) if not walls[self.home_x][y]]

    def choose_action(self, game_state):
        """
        Picks among the actions with the highest Q(s,a).
        """
        actions = game_state.get_legal_actions(self.index)

        # You can profile your evaluation time by uncommenting these lines
        # start = time.time()
        values = [self.evaluate(game_state, a) for a in actions]
        # print 'eval time for agent %d: %.4f' % (self.index, time.time() - start)

        max_value = max(values)
        best_actions = [a for a, v in zip(actions, values) if v == max_value]

        return random.choice(best_actions)

    def get_successor(self, game_state, action):
        """
        Finds the next successor which is a grid position (location tuple).
        """
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            # Only half a grid position was covered
            return successor.generate_successor(self.index, action)
        else:
            return successor

    def evaluate(self, game_state, action):
        """
        Computes a linear combination of features and feature weights
        """
        features = self.get_features(game_state, action)
        weights = self.get_weights(game_state, action)
        return features * weights

    def get_features(self, game_state, action):
        """
        Returns a counter of features for the state
        """
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        features['successor_score'] = self.get_score(successor)
        return features

    def get_weights(self, game_state, action):
        """
        Normally, weights do not depend on the game state.  They can be either
        a counter or a dictionary.
        """
        return {'successor_score': 1.0}

    # CODE: True if the cell is on our half (there ghosts cannot eat us)
    def is_home(self, pos):
        return pos[0] <= self.home_x if self.red else pos[0] >= self.home_x

    # CODE: positions of the visible enemy ghosts that can eat us (not scared)
    def get_dangerous_ghosts(self, game_state):
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        return [a.get_position() for a in enemies
                if not a.is_pacman and a.get_position() is not None and a.scared_timer <= 2]

    # CODE: A* Cells next to a ghost cost more, so the path avoids them.
    # Returns only the first action, or None if there is
    # no path or it costs max_cost or more.
    def a_star_first_action(self, game_state, goals, max_cost=float('inf')):
        walls = game_state.get_walls()
        ghosts = self.get_dangerous_ghosts(game_state)
        my_pos = game_state.get_agent_position(self.index)

        def heuristic(pos):
            return min([self.get_maze_distance(pos, g) for g in goals])

        def step_cost(pos):
            if self.is_home(pos):
                return 1
            dists = [self.get_maze_distance(pos, g) for g in ghosts]
            return 1 + 100 * sum(d <= 1 for d in dists) + 10 * sum(d == 2 for d in dists)

        fringe = util.PriorityQueue()
        fringe.push((my_pos, None, 0), heuristic(my_pos))  # (cell, first action, cost so far)
        best_cost = {my_pos: 0}
        while not fringe.is_empty():
            pos, first_action, cost = fringe.pop()
            if cost != best_cost[pos]:
                continue  
            if pos in goals:
                return first_action if cost < max_cost else None
            for action, (dx, dy) in [(Directions.NORTH, (0, 1)), (Directions.SOUTH, (0, -1)),
                                     (Directions.EAST, (1, 0)), (Directions.WEST, (-1, 0))]:
                nxt = (pos[0] + dx, pos[1] + dy)
                if walls[nxt[0]][nxt[1]]:
                    continue
                new_cost = cost + step_cost(nxt)
                if new_cost < best_cost.get(nxt, float('inf')):
                    best_cost[nxt] = new_cost
                    fringe.push((nxt, first_action or action, new_cost), new_cost + heuristic(nxt))
        return None


class OffensiveReflexAgent(ReflexCaptureAgent):
    """
  A reflex agent that seeks food. This is an agent
  we give you to get an idea of what an offensive agent might look like,
  but it is by no means the best or only way to build an offensive agent.
  """

    # CODE: before the reflex choice, decide if we go home or not, and if we go home, which entrance to use
    def choose_action(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        carrying = my_state.num_carrying
        food_list = self.get_food(game_state).as_list()
        ghosts = self.get_dangerous_ghosts(game_state)

        # CODE: on our side we are a ghost, so if we see an invader we eat it first
        if not my_state.is_pacman and my_state.scared_timer == 0:
            enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
            invaders = [a.get_position() for a in enemies if a.is_pacman and a.get_position() is not None]
            if len(invaders) > 0:
                action = self.a_star_first_action(game_state, invaders)
                if action is not None:
                    return action

        if carrying > 0:
            dist_home = min([self.get_maze_distance(my_pos, b) for b in self.boundary])
            ghost_dist = min([self.get_maze_distance(my_pos, g) for g in ghosts], default=99)
            scared_time = min([game_state.get_agent_state(i).scared_timer for i in self.get_opponents(game_state)])
            low_time = game_state.data.timeleft // 4 <= dist_home + 5  
            danger = ghost_dist <= max(2, min(5, carrying))
            # carrying enough, unless every enemy stays scared longer than the trip home
            enough = carrying >= 5 + dist_home // 2 and scared_time <= dist_home + 5
            if len(food_list) <= 2 or low_time or danger or enough:
                action = self.a_star_first_action(game_state, self.boundary)
                if action is not None:
                    return action

        # A ghost guards our way in, reach the food through an entrance far from it
        if not my_state.is_pacman and len(food_list) > 2 and len(ghosts) > 0:
            action = self.a_star_first_action(game_state, food_list, max_cost=100)
            if action is not None:
                return action

        return ReflexCaptureAgent.choose_action(self, game_state)

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        food_list = self.get_food(successor).as_list()
        features['successor_score'] = -len(food_list)  # self.getScore(successor)

        # Compute distance to the nearest food

        if len(food_list) > 0:  # This should always be True,  but better to check
            my_pos = successor.get_agent_state(self.index).get_position()
            min_distance = min([self.get_maze_distance(my_pos, food) for food in food_list])
            features['distance_to_food'] = min_distance

        # CODE: avoid being eaten and getting close to ghosts (multiagent lab)
        my_pos = successor.get_agent_state(self.index).get_position()
        ghosts = self.get_dangerous_ghosts(game_state)
        if my_pos == self.start:
            features['eaten'] = 1
        elif successor.get_agent_state(self.index).is_pacman and len(ghosts) > 0:
            ghost_dist = min([self.get_maze_distance(my_pos, g) for g in ghosts])
            if ghost_dist <= 1:
                features['ghost_too_close'] = 1
            if ghost_dist <= 5:
                features['ghost_danger'] = 6 - ghost_dist  # bigger when the ghost is closer
                # a capsule scares the ghosts, so go for it when one is close
                capsules = self.get_capsules(successor)
                features['capsules_left'] = len(capsules)
                if len(capsules) > 0:
                    features['distance_to_capsule'] = min([self.get_maze_distance(my_pos, c) for c in capsules])
        if action == Directions.STOP: features['stop'] = 1
        return features

    def get_weights(self, game_state, action):
        return {'successor_score': 100, 'distance_to_food': -1,
                'eaten': -1000, 'ghost_too_close': -500, 'ghost_danger': -10,
                'capsules_left': -200, 'distance_to_capsule': -2, 'stop': -100}


class DefensiveReflexAgent(ReflexCaptureAgent):
    """
    A reflex agent that keeps its side Pacman-free. Again,
    this is to give you an idea of what a defensive agent
    could be like.  It is not the best or only way to make
    such an agent.
    """

    # CODE: choose where to go when no invader is visible
    def choose_action(self, game_state):
        # If some of our food disappeared, an invader is there: go to that spot
        previous = self.get_previous_observation()
        if previous is not None:
            before = self.get_food_you_are_defending(previous).as_list()
            now = self.get_food_you_are_defending(game_state).as_list()
            eaten = [food for food in before if food not in now]
            if len(eaten) > 0:
                self.target = eaten[0]

        # Otherwise patrol the middle of our border
        my_pos = game_state.get_agent_position(self.index)
        if getattr(self, 'target', None) is None or my_pos == self.target:
            self.target = self.boundary[len(self.boundary) // 2]
        return ReflexCaptureAgent.choose_action(self, game_state)

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)

        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()

        # Computes whether we're on defense (1) or offense (0)
        features['on_defense'] = 1
        if my_state.is_pacman: features['on_defense'] = 0

        # Computes distance to invaders we can see
        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
        invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]
        features['num_invaders'] = len(invaders)
        if len(invaders) > 0:
            dists = [self.get_maze_distance(my_pos, a.get_position()) for a in invaders]
            features['invader_distance'] = min(dists)

            # CODE: if we are scared the invader can eat us, so follow it from 2 cells away
            if my_state.scared_timer > 0:
                features['invader_distance'] = 0
                features['scared_distance'] = abs(min(dists) - 2)
        else:
            # CODE: no invader in sight, go to the target (eaten food or border)
            features['target_distance'] = self.get_maze_distance(my_pos, self.target)

        if action == Directions.STOP: features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev: features['reverse'] = 1

        return features

    def get_weights(self, game_state, action):
        return {'num_invaders': -1000, 'on_defense': 100, 'invader_distance': -10, 'stop': -100, 'reverse': -2,
                'target_distance': -2, 'scared_distance': -10}
