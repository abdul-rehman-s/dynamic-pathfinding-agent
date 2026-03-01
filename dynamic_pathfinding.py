import tkinter as tk
from tkinter import ttk
import math
import heapq
import random
import time

# ===============================
# Cell Types
# ===============================
EMPTY, WALL, START, GOAL, VISITED, PATH = range(6)

COLORS = {
    EMPTY: "white",
    WALL: "black",
    START: "green",
    GOAL: "red",
    VISITED: "lightblue",
    PATH: "lime"
}

DIRS = [(-1,0),(1,0),(0,-1),(0,1)]

# ===============================
# Heuristics
# ===============================
def h_manhattan(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def h_euclidean(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

HEURISTICS = {
    "Manhattan": h_manhattan,
    "Euclidean": h_euclidean
}

# ===============================
# Path Reconstruction
# ===============================
def reconstruct(came_from, goal):
    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = came_from[node]
    return list(reversed(path))

# ===============================
# A* Algorithm
# ===============================
def astar(grid, start, goal, heuristic):
    rows, cols = len(grid), len(grid[0])
    g = {start:0}
    came = {start:None}
    open_heap = [(heuristic(start,goal), start)]
    visited_order = []
    visited = set()

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur in visited:
            continue

        visited.add(cur)
        visited_order.append(cur)

        if cur == goal:
            return reconstruct(came,goal), visited_order

        r,c = cur
        for dr,dc in DIRS:
            nr,nc = r+dr, c+dc
            if 0<=nr<rows and 0<=nc<cols and grid[nr][nc]!=WALL:
                new_g = g[cur] + 1
                if (nr,nc) not in g or new_g < g[(nr,nc)]:
                    g[(nr,nc)] = new_g
                    came[(nr,nc)] = cur
                    f = new_g + heuristic((nr,nc),goal)
                    heapq.heappush(open_heap,(f,(nr,nc)))
    return None, visited_order

# ===============================
# Greedy Best First Search
# ===============================
def gbfs(grid, start, goal, heuristic):
    rows, cols = len(grid), len(grid[0])
    came = {start:None}
    open_heap = [(heuristic(start,goal), start)]
    visited_order = []
    visited = set()

    while open_heap:
        _, cur = heapq.heappop(open_heap)
        if cur in visited:
            continue

        visited.add(cur)
        visited_order.append(cur)

        if cur == goal:
            return reconstruct(came,goal), visited_order

        r,c = cur
        for dr,dc in DIRS:
            nr,nc = r+dr, c+dc
            if 0<=nr<rows and 0<=nc<cols and grid[nr][nc]!=WALL:
                if (nr,nc) not in visited:
                    came[(nr,nc)] = cur
                    heapq.heappush(open_heap,(heuristic((nr,nc),goal),(nr,nc)))
    return None, visited_order

ALGORITHMS = {
    "A* Search": astar,
    "Greedy Best-First": gbfs
}

# ===============================
# GUI
# ===============================
class App:
    def __init__(self, root):
        self.root = root
        self.rows = 20
        self.cols = 20
        self.cell = 25

        self.start = (0,0)
        self.goal = (19,19)

        self.grid = [[EMPTY]*self.cols for _ in range(self.rows)]

        self.create_ui()
        self.draw()

    def create_ui(self):
        top = tk.Frame(self.root)
        top.pack()

        self.algo_var = tk.StringVar(value="A* Search")
        self.heur_var = tk.StringVar(value="Manhattan")
        self.tool_var = tk.StringVar(value="Wall")

        ttk.Label(top,text="Algorithm").pack(side=tk.LEFT)
        ttk.Combobox(top,textvariable=self.algo_var,
                     values=list(ALGORITHMS.keys()),
                     width=20).pack(side=tk.LEFT)

        ttk.Label(top,text="Heuristic").pack(side=tk.LEFT)
        ttk.Combobox(top,textvariable=self.heur_var,
                     values=list(HEURISTICS.keys()),
                     width=12).pack(side=tk.LEFT)

        ttk.Button(top,text="Run",command=self.run).pack(side=tk.LEFT,padx=5)
        ttk.Button(top,text="Clear",command=self.clear).pack(side=tk.LEFT)
        ttk.Button(top,text="Random Maze",command=self.random_maze).pack(side=tk.LEFT)

        tool_frame = tk.Frame(self.root)
        tool_frame.pack()

        ttk.Label(tool_frame,text="Tool:").pack(side=tk.LEFT)
        ttk.Radiobutton(tool_frame,text="Wall",
                        variable=self.tool_var,value="Wall").pack(side=tk.LEFT)
        ttk.Radiobutton(tool_frame,text="Start",
                        variable=self.tool_var,value="Start").pack(side=tk.LEFT)
        ttk.Radiobutton(tool_frame,text="Goal",
                        variable=self.tool_var,value="Goal").pack(side=tk.LEFT)
        ttk.Radiobutton(tool_frame,text="Erase",
                        variable=self.tool_var,value="Erase").pack(side=tk.LEFT)

        self.metrics = ttk.Label(self.root,text="")
        self.metrics.pack()

        self.canvas = tk.Canvas(self.root,
                                width=self.cols*self.cell,
                                height=self.rows*self.cell)
        self.canvas.pack()
        self.canvas.bind("<Button-1>",self.click)

    def draw(self):
        self.canvas.delete("all")
        for r in range(self.rows):
            for c in range(self.cols):
                color = COLORS[self.grid[r][c]]
                if (r,c)==self.start:
                    color = COLORS[START]
                if (r,c)==self.goal:
                    color = COLORS[GOAL]

                self.canvas.create_rectangle(
                    c*self.cell, r*self.cell,
                    (c+1)*self.cell, (r+1)*self.cell,
                    fill=color, outline="gray"
                )

    def click(self,event):
        r = event.y//self.cell
        c = event.x//self.cell
        tool = self.tool_var.get()

        if tool=="Wall" and (r,c)!=self.start and (r,c)!=self.goal:
            self.grid[r][c] = WALL
        elif tool=="Erase":
            self.grid[r][c] = EMPTY
        elif tool=="Start" and (r,c)!=self.goal:
            self.start = (r,c)
        elif tool=="Goal" and (r,c)!=self.start:
            self.goal = (r,c)

        self.draw()

    def clear(self):
        self.grid = [[EMPTY]*self.cols for _ in range(self.rows)]
        self.draw()

    def random_maze(self):
        for r in range(self.rows):
            for c in range(self.cols):
                if (r,c)!=self.start and (r,c)!=self.goal:
                    self.grid[r][c] = WALL if random.random()<0.3 else EMPTY
        self.draw()

    def run(self):
        heuristic = HEURISTICS[self.heur_var.get()]
        algo = ALGORITHMS[self.algo_var.get()]

        temp_grid = [row[:] for row in self.grid]

        start_time = time.time()
        path, visited = algo(temp_grid,self.start,self.goal,heuristic)
        elapsed = (time.time()-start_time)*1000

        for r,c in visited:
            if (r,c)!=self.start and (r,c)!=self.goal:
                self.grid[r][c] = VISITED
                self.draw()
                self.root.update()
                time.sleep(0.01)

        if path:
            for r,c in path:
                if (r,c)!=self.start and (r,c)!=self.goal:
                    self.grid[r][c] = PATH
                    self.draw()
                    self.root.update()
                    time.sleep(0.03)

        cost = len(path)-1 if path else 0
        self.metrics.config(
            text=f"Nodes Visited: {len(visited)} | Path Cost: {cost} | Time: {elapsed:.1f} ms"
        )

# ===============================
# Main
# ===============================
if __name__ == "__main__":
    root = tk.Tk()
    root.title("Dynamic Pathfinding Agent (Tkinter)")
    app = App(root)
    root.mainloop()