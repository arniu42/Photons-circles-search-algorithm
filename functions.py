import numpy as np
from tqdm import tqdm
import loky
# import matplotlib.pyplot as plt


def generate_dataset():

    num_random_points = 500
    num_points_on_circle = 20

    random_points_region = 50
    center_region = 3
    min_radius = 2
    max_radius = 4
    radial_spread = 0.2

    rng = np.random.default_rng(361)
    random_points = (rng.random((num_random_points, 2)) - 0.5) * random_points_region

    center = (rng.random(2) - 0.5) * center_region
    radius = min_radius + (max_radius - min_radius) * rng.random()
    random_radial_spread = (rng.random(num_points_on_circle) - 0.5) * radial_spread
    random_angles = rng.random(num_points_on_circle) * 2 * np.pi

    points_on_circle = (
        center
        + (
            (radius + random_radial_spread)
            * np.vstack([np.cos(random_angles), np.sin(random_angles)])
        ).T
    )

    # mix in points_on_circle to random_points

    points = np.concatenate([random_points, points_on_circle])
    rng.shuffle(points, axis=0)

    print("Center:", center)
    print("Radius:", radius)

    return points, center, radius


def get_histogram(points, n_bins=100, num_cpus=16):
    def histogram_intersections(i, points, xedges, yedges):
        base_point = points[i]
        other_points = points[i + 1 :]

        midpoints = (other_points + base_point) * 0.5
        midperp_dirs = (other_points - base_point)[:, ::-1] * np.array([1, -1])

        midpoint_idx = np.arange(len(midpoints))

        X, Y = np.meshgrid(midpoint_idx, midpoint_idx)
        r, c = np.triu_indices_from(X, k=1)
        pairs = np.column_stack((X[r, c], Y[r, c]))

        mid1 = midpoints[pairs[:, 0]]
        mid2 = midpoints[pairs[:, 1]]
        dir1 = midperp_dirs[pairs[:, 0]]
        dir2 = midperp_dirs[pairs[:, 1]]

        with np.errstate(divide="ignore", invalid="ignore"):
            cross_x = np.divide(
                (
                    -dir1[:, 1] * dir2[:, 0] * mid1[:, 0]
                    + dir1[:, 0]
                    * (dir2[:, 1] * mid2[:, 0] + dir2[:, 0] * (mid1[:, 1] - mid2[:, 1]))
                ),
                (-dir1[:, 1] * dir2[:, 0] + dir1[:, 0] * dir2[:, 1]),
            )
            cross_y = np.divide(
                -dir1[:, 0] * dir2[:, 1] * mid1[:, 1]
                + dir1[:, 1]
                * (dir2[:, 1] * (mid1[:, 0] - mid2[:, 0]) + dir2[:, 0] * mid2[:, 1]),
                (dir1[:, 1] * dir2[:, 0] - dir1[:, 0] * dir2[:, 1]),
            )
        count, _, _ = np.histogram2d(cross_x, cross_y, bins=[xedges, yedges])
        return count

    x_min, x_max = points[:, 0].min(), points[:, 0].max()
    y_min, y_max = points[:, 1].min(), points[:, 1].max()

    xedges = np.linspace(x_min, x_max, n_bins + 1)
    yedges = np.linspace(y_min, y_max, n_bins + 1)

    executor = loky.get_reusable_executor(max_workers=num_cpus)

    jobs = [
        executor.submit(histogram_intersections, i, points, xedges, yedges)
        for i in range(len(points))
    ]

    job_results = [
        j.result()
        for j in tqdm(
            jobs,
            total=len(jobs),
        )
    ]

    histogram = np.sum(job_results, axis=0).T

    return (xedges, yedges, histogram)


# def plot_dataset(points, center, radius):
#     plt.figure(figsize=(6, 6))
#     plt.scatter(points[:, 0], points[:, 1], s=2, c="blue")
#     circle = plt.Circle(center, radius, color="red", fill=False)
#     plt.gca().add_artist(circle)
#     plt.xlim(-25, 25)
#     plt.ylim(-25, 25)
#     plt.gca().set_aspect("equal", adjustable="box")
#     plt.show()
