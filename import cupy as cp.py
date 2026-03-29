import cupy as cp
import time
import os

def clear_console():
    os.system('cls' if os.name == 'nt' else 'clear')


def simulate_craps_gpu(trials, batch=100_000_000):
    total_wins = cp.array(0)  # keep on GPU
    remaining = trials
    done = 0

    start_time = time.time()

    while remaining > 0:
        n = min(batch, remaining)

        # First roll
        rolls = cp.random.randint(1, 7, size=(n, 2), dtype=cp.int8)
        s = rolls.sum(axis=1)

        win = (s == 7) | (s == 11)
        lose = (s == 2) | (s == 3) | (s == 12)

        total_wins += cp.count_nonzero(win)

        active_points = s[~(win | lose)]

        while active_points.size > 0:
            rolls = cp.random.randint(1, 7, size=(active_points.size, 2), dtype=cp.int8)
            s2 = rolls.sum(axis=1)

            hit = (s2 == active_points)
            seven = (s2 == 7)

            total_wins += cp.count_nonzero(hit)

            keep = ~(hit | seven)
            active_points = active_points[keep]

        # Progress update (CPU side, lightweight)
        done += n
        remaining -= n

        progress = done / trials
        elapsed = time.time() - start_time
        speed = done / elapsed if elapsed > 0 else 0

        bar_length = 30
        filled = int(bar_length * progress)
        bar = "█" * filled + "-" * (bar_length - filled)

        print(f"\r[{bar}] {progress*100:5.1f}% | {int(speed):,} sims/sec", end="")

    print()  # new line after bar
    return int(total_wins.get())  # move to CPU once at end


if __name__ == "__main__":
    trials = 100_000_000_000  # 100 trillion

    clear_console()

    print("Running on GPU...")
    wins = simulate_craps_gpu(trials)

    win_rate = wins / trials * 100
    print(f"Win rate: {win_rate:.2f}%")