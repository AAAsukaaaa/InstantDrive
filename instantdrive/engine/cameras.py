# Derived from InstantGS (Apache-2.0). Modified for InstantDrive.
import random
from collections import Counter

from . import Camera as NativeCamera


class Camera(NativeCamera):
    def __init__(
        self,
        uid,
        image_name,
        transforms,
        tanfovx,
        tanfovy,
        image_stack,
        image,
        image_index,
        *,
        resolution=None,
    ):
        view, center, rotation = transforms
        height, width = resolution if resolution is not None else image.shape[1:]
        super().__init__(
            uid, height, width, view, center, rotation, tanfovx, tanfovy, image_stack, image_index, image
        )
        self.image_name = image_name
        self.resolution_key = (height, width)


def shuffled_stack(rows):
    indices = rows.copy()
    random.shuffle(indices)
    indices.reverse()
    return indices


class CameraSet:
    def sample_camera_batches(self, schedule, iterations):
        resolution_cameras = self.resolution_cameras
        self.resolution_cameras = []
        rows = list(range(len(self.cameras)))
        stack = rows[::-1]
        ids = {}
        shapes = [ids.setdefault(cam.resolution_key, len(ids)) for cam in self.cameras]
        counts = Counter(shapes)
        used = [set() for _ in resolution_cameras]
        batches = []
        iteration_plan = schedule.iteration_plan
        for iteration in range(1, iterations):
            size, resolution_index = iteration_plan[iteration]
            batch = []
            while len(batch) < size:
                if not stack:
                    stack = shuffled_stack(rows)
                if not batch:
                    batch.append(stack.pop())
                    shape = shapes[batch[0]]
                    continue
                if len(batch) == counts[shape]:
                    break
                for j in range(len(stack) - 1, -1, -1):
                    row = stack[j]
                    if shapes[row] == shape and row not in batch:
                        break
                else:
                    stack[:0] = shuffled_stack(rows)
                    continue
                batch.append(row)
                stack[j] = stack[-1]
                stack.pop()
            used[resolution_index].update(batch)
            batches.append((iteration, batch))
        selected, indices = [], []
        for cameras, drawn in zip(resolution_cameras, used):
            index = {}
            for row in sorted(drawn):
                index[row] = len(selected)
                selected.append(cameras[row])
            indices.append(index)
        camera_batches = []
        for iteration, batch in batches:
            index = indices[iteration_plan[iteration][1]]
            camera_batches.append((iteration, [index[row] for row in batch]))
        return camera_batches, selected, self.stacked_transforms
