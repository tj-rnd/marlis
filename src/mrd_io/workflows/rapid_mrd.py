"""Acquire RAPID into one MRD and replay the complete analysis from it."""

from concurrent.futures import ThreadPoolExecutor

from sequences.dwi.rapid import analyze_rapid, directional_adc

from .adc_mrd import read_dwi_series_mrd, write_dwi_series_mrd


def read_rapid_mrd(path):
    """Recover completed volumes and calculate the shared-mask results if complete."""
    images, metadata, status = read_dwi_series_mrd(path, sequence_name="rapid")
    if status != "completed":
        return images, None
    return images, analyze_rapid(
        [image.reconstruction.image for image in images],
        [entry["direction_id"] for entry in metadata["weightings"]],
        [image.central_b for image in images],
    )


def run_rapid_mrd(controller, path, *, series, direction_ids, on_window=None,
                  on_image=None, on_map=None, gradient_full_scale_t_per_m=None):
    """Report live images and calculate each preliminary ADC on a background thread."""
    if len(series) != len(direction_ids) or not series or direction_ids[0] != 0 or direction_ids[-1] != 0:
        raise ValueError("RAPID requires the planned direction ID for each volume and two bounding references.")
    metadata = [
        {"direction_id": direction, "reference": ("start" if index == 0 else "end") if direction == 0 else None}
        for index, direction in enumerate(direction_ids)
    ]
    pending = []
    reference = None
    weighted = []

    def publish_ready(wait=False):
        while pending and (wait or pending[0][0].done()):
            future, direction, image = pending.pop(0)
            on_map(direction, future.result(), image)

    def receive_window(completed, total):
        publish_ready()
        if on_window is not None:
            on_window(completed, total)

    def receive_image(index, image):
        nonlocal reference
        direction = direction_ids[index]
        if on_image is not None:
            on_image(index, direction, image)
        if index == 0:
            reference = image.reconstruction.image
        elif direction and on_map is not None:
            weighted.append(image)
            if direction_ids[index + 1] != direction:
                images = [item.reconstruction.image for item in weighted]
                b = [item.central_b for item in weighted]
                future = pool.submit(directional_adc, reference, images, b)
                pending.append((future, direction, image))
                weighted.clear()
        publish_ready()

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="rapid-adc") as pool:
        write_dwi_series_mrd(
            controller, path, series=series, sequence_name="rapid", entries_metadata=metadata,
            series_metadata={"gradient_full_scale_t_per_m": gradient_full_scale_t_per_m},
            fit_description="RAPID positive-shell OLS; 20% mean-reference mask with one-voxel erosion; nominal central-line b",
            on_image=receive_image if on_image is not None or on_map is not None else None,
            on_window=receive_window if on_window is not None or on_map is not None else None,
        )
        publish_ready(wait=True)
    try:
        return read_rapid_mrd(path)
    except ValueError as error:
        raise ValueError(f"{error} MRD saved to {path}") from error
