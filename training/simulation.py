"""Floor-plan + commuter simulation, copied unchanged from data_generation.ipynb
(cells 1, 2, 5, 6, 11) so other notebooks can import it:

    from simulation import loadPlan, dataset, FloorPlan, POI, Grid, Trajectory, draw_plan

If you change the simulation, change it here AND in the notebook (or import it there too).
"""
from __future__ import annotations


# ======================================================================
# ---- from data_generation.ipynb cell 1 ----
#data structure for "ground truths"

import random


from dataclasses import dataclass, field
import numpy as np
from matplotlib.path import Path
from scipy.ndimage import distance_transform_edt
import math

Point = tuple[float, float] # (x, y) in meters, door frame: door at (0,0), +y = into the building


@dataclass
class POI:
    name: str
    center: Point
    radius: float
    weight: float # a popularity value
    dwell_min: tuple[float, float] # dwell min time, dwell time range (ie min 1 minute, rests up to 2 minutes)


@dataclass
class FloorPlan:
    outline: list[Point] # external walls, vertices in order
    obstacles: list[list[Point]] = field(default_factory=list )#internal walls, bookshelves, whatever
    pois: list[POI] = field(default_factory=list) #poi weights should sum to .9
    door: Point = (0.0, 0.0) # typically 0,0, but could be anywhere on the outside wall

    # this is one of those things that ai writes, 
    # and i cant disagree that it exists, but if this was purely by hand id never do this
    def __post_init__(self):
        
        x, y = self.door
        shell = Path(self.outline)

        #added this
        acc = 0
        for poi in self.pois: 
            acc+=poi.weight
        if not math.isclose(acc, 0.9): raise ValueError('invalid poi weight sum')
        
        if not shell.contains_point((x, y + 0.5)):
            raise ValueError(f"door {self.door}: 0.5 m in +y is outside the outline")
        if shell.contains_point((x, y - 0.5)):
            raise ValueError(f"door {self.door}: 0.5 m in -y is inside; door must be on a bottom wall")
        for obs in self.obstacles:
            if Path(obs).contains_point((x, y + 0.5)):
                raise ValueError("door is blocked by an obstacle")

    def rasterize(self, res: float = 0.1, pad: float = 1.0) -> Grid:
        """Vector plan -> walkable mask + clearance map at `res` meters per cell."""
        xs, ys = zip(*self.outline)
        x0, y0 = min(xs) - pad, min(ys) - pad
        x1, y1 = max(xs) + pad, max(ys) + pad
        gx = np.arange(x0, x1, res) + res / 2     # cell centers
        gy = np.arange(y0, y1, res) + res / 2
        X, Y = np.meshgrid(gx, gy)
        pts = np.column_stack([X.ravel(), Y.ravel()])

        walk = Path(self.outline).contains_points(pts)
        for obs in self.obstacles:
            walk &= ~Path(obs).contains_points(pts)
        walk = walk.reshape(X.shape)

        clearance = distance_transform_edt(walk) * res  # meters to the nearest wall
        return Grid(walk, clearance, origin=(x0, y0), res=res)

    #return random draw poi
    #note none means we just go to the door
    def getPoi(self, rng: np.random.Generator, current: POI | None = None, allow_door: bool = True) -> POI | None:
        if allow_door and rng.uniform() < .1: # if you roll the door
            return None
        options = [p for p in self.pois if p is not current]
        if not options: # if you double roll you also go to the door
            return None
        w = np.array([p.weight for p in options], dtype=float)
        return options[rng.choice(len(options), p=w / w.sum())]
            


@dataclass
class Grid:
    walkable: np.ndarray # bool [rows, cols]; this is the model's label
    clearance: np.ndarray # float meters; used by every walker
    origin: Point # world (x, y) of cell [0, 0]'s corner
    res: float

    def to_cell(self, x: float, y: float) -> tuple[int, int]:
        return int((y - self.origin[1]) / self.res), int((x - self.origin[0]) / self.res)


# ---- from data_generation.ipynb cell 2 ----
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle

#fun little visualization tool
def draw_plan(plan: FloorPlan, ax=None, show_labels: bool = True, paths=[]):
    if ax is None:
        _, ax = plt.subplots(figsize=(8, 6))

    ax.add_patch(Polygon(plan.outline, closed=True, fill=False, edgecolor="black", linewidth=2))

    for obs in plan.obstacles:
        ax.add_patch(Polygon(obs, closed=True, facecolor="tab:blue", edgecolor="tab:blue", alpha=0.6))

    for poi in plan.pois:
        ax.add_patch(Circle(poi.center, poi.radius, facecolor="red", edgecolor="red", alpha=0.3))
        ax.plot(*poi.center, "r.", markersize=6)
        if show_labels:
            x, y = poi.center
            ax.text(x, y + poi.radius + 0.5, f"w={poi.weight}",
                    ha="center", va="bottom", fontsize=8, color="red")

    ax.plot(*plan.door, marker="^", color="green", markersize=10)
    ax.text(plan.door[0], plan.door[1] - 0.6, "door", ha="center", va="top", fontsize=8)

    ax.set_aspect("equal") # meters look like meters
    ax.autoscale_view() # patches don't trigger autoscaling on their own
    ax.margins(0.05)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.grid(True, alpha=0.2)
    return ax


# ---- from data_generation.ipynb cell 5 ----
import numpy as np
from dataclasses import dataclass, field

#structs
@dataclass
class Trajectory:
    '''
    note that simulated data will be 1hz. for the prototype, i will be downscaling the ronin outputs to 1hz
    this is to save on storage and compute
    '''
    trace_raw: np.ndarray # path, (T, 2) [(x,y),...]. T (in seconds) is just len(trace)
    traj_class: int # 0=bounce, 1=commute
    trace_drift: np.ndarray | None = None # ronin drift simulated version

    #crude drift injection, kind of just guessing the actual drift/10
    #in the ronin paper they site ground truth drift @ .3/10m so thats probably our floor
    #we do not inject drift if we are sitting still
    def inject_drift(self, rng: np.random.Generator, err_10min: float = 0.3):
        raw = self.trace_raw.astype(float)
        steps = rng.normal(0.0, err_10min / np.sqrt(6000), size=(len(raw) - 1, 2))
        still = np.all(np.diff(raw, axis=0) == 0, axis=1)
        steps[still] = 0
        self.trace_drift = raw + np.vstack(([0.0, 0.0], np.cumsum(steps, axis=0)))


# ---- from data_generation.ipynb cell 6 ----
import heapq
from itertools import count

@dataclass
class dataset:
    plan: FloorPlan
    grid: Grid = field(init=False) #the traversable grid
    traces: list[Trajectory] = field(default_factory=list) # list of trajectories

    margin: float = .1 #minimum wall clearance
    seed: int = 1337

    rng: np.random.Generator = field(init=False)


    def __post_init__(self):
        self.grid = self.plan.rasterize()
        self.rng = np.random.default_rng(self.seed)

    #adapted from above, this one just also draws the drift versions of our dataset
    def drawSelf(self, ax=None, show_labels: bool = True, show_raw: bool = False):
        ax = draw_plan(self.plan, ax=ax, show_labels=show_labels)

        colors = {0: "tab:orange", 1: "tab:purple"}   # 0 = bounce, 1 = commute
        for tr in self.traces:
            color = colors.get(tr.traj_class, "gray")
            if show_raw:
                ax.plot(tr.trace_raw[:, 0], tr.trace_raw[:, 1],
                        color="gray", lw=0.5, alpha=0.4)
            if tr.trace_drift is not None:
                ax.plot(tr.trace_drift[:, 0], tr.trace_drift[:, 1],
                        color=color, lw=0.8, alpha=0.7)
        return ax


    def is_free(self, x, y):
        r, c = self.grid.to_cell(x, y)
        rows, cols = self.grid.clearance.shape
        if not (0 <= r < rows and 0 <= c < cols):
            return False
        return self.grid.clearance[r, c] >= self.margin


    #will this step collide with or pass through some wall/obstacle
    def getValidStep(self, x, y, traj, speed, steps=10):
        rad = traj * math.pi / 180

        #note that we pass speed as m/s, but are working in 10hz, so /10
        x_next = x + speed / 10 * math.cos(rad)
        y_next = y + speed / 10 * math.sin(rad)

        #size of each sub-step we check for intersection
        x_step = (x_next - x) / steps   # FIX: was (x - x_next), which checked behind us
        y_step = (y_next - y) / steps

        #tracks our last inbounds spot
        x_last = x
        y_last = y
        for i in range(1, steps + 1):
            x_cur = x + x_step * i
            y_cur = y + y_step * i

            #check bounds vs walls & obstacles
            if not self.is_free(x_cur, y_cur):
                return [False, x_last, y_last]

            x_last, y_last = x_cur, y_cur

        return [True, x_next, y_next]


    #max_t is time in seconds
    #guy who aimlessly wanders
    def simulate_bouncer(self, speed, max_t, max_tries=20, err=.5):
        #legit jst 0,0 deluxe
        dx, dy = self.plan.door
        trace = [(dx, dy)]
        x, y = dx, dy + 2 * self.margin # gets us away from the wall
        heading = 90 + self.rng.uniform(-30, 30) #ensure first step is into the building

        for t in range(1, max_t):
            ok, x_new, y_new = self.getValidStep(x, y, heading, speed)

            tries = 0
            while not ok and tries < max_tries:   # hit something: new random direction
                heading = self.rng.uniform(0, 360)
                ok, x_new, y_new = self.getValidStep(x, y, heading, speed)
                tries += 1

            x, y = x_new, y_new
            trace.append((x, y))

        ntrajectory = Trajectory(
            trace_raw=np.array(trace),
            traj_class=0,
        )
        ntrajectory.inject_drift(self.rng, err_10min=err)
        self.traces.append(ntrajectory)
        return ntrajectory # incase i wanna play with it later idk


    dirs = [ #shout out to neetcode for teaching me this
                (-1, -1),
                (-1, 0),
                (-1, 1),
                (0, -1),
                (0, 1),
                (1, -1),
                (1, 0),
                (1, 1)
            ]
    
    def a_star(self, start, goal):

        @dataclass(eq=False)
        class Node:
            position: tuple[int, int] # (row, col) grid cell
            heuristic: float #straight line hyp from this node to goal's centre
            parent: Node | None = None
            acc: float = field(init=False) # acc
            est_total: float = field(init=False)
        
            def __post_init__(self):
                self.acc = 0.0 if self.parent is None else self.parent.acc + self.step_cost(self.parent)
                self.est_total = self.acc + self.heuristic

            #get cost of moving between two nodes
            def step_cost(self, other: Node) -> float:
                dr = self.position[0] - other.position[0]
                dc = self.position[1] - other.position[1]
                return math.hypot(dr, dc)

        # straight line distance between two positions
        def get_h(a,b): return math.hypot(a[0] - b[0], a[1] - b[1])

        rows, cols = self.grid.clearance.shape
        counter = count()
        
        start_n = Node(
            position=start, 
            heuristic=get_h(start, goal)
        )
            
        open_nodes = [(start_n.est_total, next(counter), start_n)]
        explored = {start: start_n}

        while open_nodes:
            _, _, current = heapq.heappop(open_nodes)

                #pruning
            if current is not explored[current.position]:
                continue

                # reached the goal: walk parents back to the start
                
            if current.position == goal:
                path = []
                node = current
                while node is not None:
                    path.append(node.position)
                    node = node.parent
                return path[::-1]

            r, c = current.position
            for dr, dc in self.dirs:
                nr, nc = r + dr, c + dc

                if not (0 <= nr < rows and 0 <= nc < cols):
                    continue

                if self.grid.clearance[nr, nc] < self.margin:
                    continue
        
                considering = Node(
                    position=(nr, nc),
                    heuristic=get_h((nr, nc), goal),
                    parent=current,
                )
        
                old = explored.get((nr, nc))
                if old is None or considering.acc < old.acc:
                    explored[(nr, nc)] = considering
                    heapq.heappush(open_nodes, (considering.est_total, next(counter), considering))
                        
        return None
                
        
    #converter from the a* output back to our rasterized grid
    def cell_to_xy(self, cell):
        r, c = cell
        return (self.grid.origin[0] + (c + 0.5) * self.grid.res, self.grid.origin[1] + (r + 0.5) * self.grid.res)

    #resample & interp along our a* output path 
    def walk_path(self, points: np.ndarray, speed: float):
        seg = np.linalg.norm(np.diff(points, axis=0), axis=1) # length of each segment
        s = np.concatenate([[0.0], np.cumsum(seg)]) # distance along path at each point
        total = s[-1]

        #break case for destination alr reached
        if total == 0:
            return np.empty((0, 2))
    
        step = speed / 10 # convert to speed in 10hz
        targets = np.arange(step, total, step) # distance reached at each tick
        targets = np.append(targets, total)
    
        x = np.interp(targets, s, points[:, 0])
        y = np.interp(targets, s, points[:, 1])
        return np.column_stack([x, y])

    
    #someone who travels to a poi, sits there, then leaves
    #we implement some version of a*
    #ticks r 10hz
    def simulate_commuter(self, speed, max_t, err=.5):
        mypos = self.plan.door
        trace = [mypos]
        current = None

        #while we have not hit max time
        while len(trace) < max_t:

            dest = self.plan.getPoi(self.rng, current, allow_door=current is not None)

            #exit case, rolled door
            if dest is None:
                break

            #gets a random point in the poi circle
            r = dest.radius * math.sqrt(self.rng.uniform())
            theta = 2 * math.pi * self.rng.uniform()
            dest_coords = (dest.center[0] + r * math.cos(theta),
                           dest.center[1] + r * math.sin(theta))
            
            # seat landed in a wall/obstacle; reroll
            if not self.is_free(*dest_coords):
                continue

            cells = self.a_star(self.grid.to_cell(*mypos), self.grid.to_cell(*dest_coords))

            # unreachable; reroll
            if cells is None:
                continue

            #convert from cells back to our coordinate plane, exact start and end
            pts = np.array([mypos] + [self.cell_to_xy(c) for c in cells[1:-1]] + [dest_coords])

            #interp to a real walk speed
            leg = self.walk_path(pts, speed)

            trace.extend(map(tuple, leg))
            mypos = dest_coords
            current = dest

            #rest timer
            low, extra = dest.dwell_min
            restTime = int(600 * (low + self.rng.uniform() * extra))
            trace += [mypos] * restTime

        # trim to our max time
        trace = trace[:max_t] 
        mypos = trace[-1]

        #10% of the time we simulate a phone dying or the app closing or whatever
        #there is kind of a bug here where 10% of runs just dont exist but im too lazy to fix that
        if self.rng.uniform(0,1) > .1: 
            #return home
            # 0,0 is not a legal square because of the wall. we path to a single step inside
            inside = (self.plan.door[0], self.plan.door[1] + 2 * self.margin) 
            home_cells = self.a_star(self.grid.to_cell(*mypos), self.grid.to_cell(*inside))
            if home_cells is not None:
                home_pts = np.array(
                    [mypos]
                    + [self.cell_to_xy(c) for c in home_cells[1:-1]]
                    + [inside, self.plan.door] # then we add our final step
                )
                trace.extend(map(tuple, self.walk_path(home_pts, speed)))

        #create trace
        ntrajectory = Trajectory(
            trace_raw=np.array(trace),
            traj_class=1,
        )

        #inject drift
        ntrajectory.inject_drift(self.rng, err_10min=err)
        self.traces.append(ntrajectory)
        return ntrajectory


# ---- from data_generation.ipynb cell 11 ----
import json, math

#i downloaded a bunch of images and put them in imgs
#i then had claude generate make some jsons w/ metadata for generating floorplans based on actual library floorplans i found online
#everything goes in the transformer hole
#im heavily relying on claudeulation to get myself through the synthetic data section

#this just loads the json floorplan
def loadPlan(path):
    d = json.load(open(path))
    s = d["scale_m_per_px"]
    dx, dy = d["door_px"]
    ix, iy = d["door_inward_px"]
    th = math.pi / 2 - math.atan2(-iy, ix) # image y points down; rotate inward onto +y
    c, sn = math.cos(th), math.sin(th)

    def tf(p):
        x, y = (p[0] - dx) * s, -(p[1] - dy) * s # door to origin, pixels to meters, flip y
        return (x * c - y * sn, x * sn + y * c)

    return FloorPlan(
        outline=[tf(p) for p in d["outline"]],
        obstacles=[[tf(p) for p in o] for o in d["obstacles"]],
        pois=[POI(p["name"], tf(p["center_px"]), p["radius_px"] * s, p["weight"], tuple(p["dwell_min"]))
              for p in d["pois"]],
    )

