import numpy as np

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



def plot_dataset(points, center, radius):
    plt.figure(figsize=(6, 6))
    plt.scatter(points[:, 0], points[:, 1], s=2, c='blue')
    circle = plt.Circle(center, radius, color="red", fill=False)
    plt.gca().add_artist(circle)
    plt.xlim(-25, 25)
    plt.ylim(-25, 25)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.show()