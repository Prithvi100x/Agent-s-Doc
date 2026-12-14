"""2D geometry on (x, y) tuples and (x, y, w, h) rectangles."""
import math


def distance(p, q):
    return math.hypot(q[0] - p[0], q[1] - p[1])


def manhattan(p, q):
    return abs(q[0] - p[0]) + abs(q[1] - p[1])


def area(rect):
    return rect[2] * rect[3]


def perimeter(rect):
    return 2 * (rect[2] + rect[3])


def contains_point(rect, p):
    x, y, w, h = rect
    return x <= p[0] < x + w and y <= p[1] < y + h


def centroid(points):
    n = len(points)
    return (sum(p[0] for p in points) / n, sum(p[1] for p in points) / n)


def bounding_box(points):
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    return (min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
