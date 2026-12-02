"""Run SNRAware independently of the scanner and publish MRD-keyed comparisons."""

from collections.abc import Iterator
from queue import Empty, Queue
from threading import Event

import numpy as np
from PySide6.QtCore import QThread, Signal

from mrd_io import read_mrd
from mrd_io.workflows.adc_mrd import AdcImage, read_dwi_series_mrd
from mrd_io.workflows.dwi_mrd import reconstruct_dwi_mrd
from mrd_io.workflows.rare_mrd import reconstruct_rare_mrd
from sequences.dwi.adc import fit_adc_map
from sequences.dwi.rapid import analyze_rapid, direction_label

from .comparison import SnrawareComparison
from .mrd_storage import write_snraware_mrd
from .processing import process_volume
from .qc_archive import write_snraware_qc
from .resources import REDEEM_VERSION, resolve_resource


class AdcSnrawareStream:
    """Send completed ADC Map volumes and the terminal acquisition state to one worker."""

    def __init__(self, total: int):
        self.total = total
        self._next_index = 0
        self._finished = False
        self._updates: Queue[tuple[int, AdcImage] | bool] = Queue()

    def add(self, index: int, image: AdcImage) -> None:
        if self._finished or index != self._next_index or index >= self.total:
            raise ValueError("SNRAware ADC volumes must arrive once, in acquisition order.")
        self._next_index += 1
        self._updates.put((index, image))

    def finish(self, successful: bool) -> None:
        if not self._finished:
            self._finished = True
            self._updates.put(successful)

    def updates(self, cancel: Event) -> Iterator[tuple[int, AdcImage] | bool]:
        while not cancel.is_set():
            try:
                update = self._updates.get(timeout=0.1)
            except Empty:
                continue
            if cancel.is_set():
                return
            yield update
            if isinstance(update, bool):
                return


class SnrawareWorker(QThread):
    status = Signal(object, str)
    comparison = Signal(object, object, object)

    def __init__(self, path, parent=None, *, adc_stream: AdcSnrawareStream | None = None,
                 resource: str | None = None):
        super().__init__(parent)
        self.path = path
        self.cancel = Event()
        self.adc_stream = adc_stream
        self.resource_key = resource
        self.resource = None
        self._products: dict[int | str, SnrawareComparison] = {}
        self._measurement_id = ""

    def run(self):
        message = "SNRAware complete."
        try:
            if self.adc_stream is None:
                self._process()
            else:
                message = self._process_adc_stream(self.adc_stream)
        except Exception as error:
            reason = str(error) or type(error).__name__
            message = f"SNRAware unavailable: {reason}"
        if self.cancel.is_set():
            message = "SNRAware cancelled."
        if self._products:
            message = self._save_products(message)
        self.status.emit(self.path, message)

    def _save_products(self, message: str) -> str:
        self.status.emit(self.path, "SNRAware · saving images to MRD…")
        products, self._products = self._products, {}
        try:
            saved_path = write_snraware_mrd(
                self.path, {key: comparison.image for key, comparison in products.items()},
                expected_measurement_id=self._measurement_id,
                processing_method=f"REDEEM CORE {REDEEM_VERSION} SNRAware",
                raw_products={key: item.raw for key, item in products.items() if item.raw is not None},
                q_corrected_products={key: item.q_corrected for key, item in products.items()
                                      if item.q_corrected is not None},
            )
        except Exception as error:
            return f"{message} Could not save SNRAware images to MRD: {error}"
        message = f"{message} Images saved in {saved_path.name}."
        try:
            write_snraware_qc(saved_path, self._measurement_id,
                              {key: comparison.qc for key, comparison in products.items()})
        except Exception as error:
            return f"{message} Could not save SNRAware QC: {error}"
        return message

    def _publish(self, key, comparison):
        if not self.cancel.is_set():
            self._products[key] = comparison
            self.comparison.emit(self.path, key, comparison)

    def _predict(self, run, reconstruction, key, label, weighting=None, *, allow_completed_weighting=False):
        measurement_id = run.header.measurement_information.measurement_id
        if not measurement_id or self._measurement_id not in ("", measurement_id):
            raise ValueError("The SNRAware source MRD changed or has no measurement ID.")
        self._measurement_id = measurement_id
        options = {"allow_completed_weighting": True} if allow_completed_weighting else {}
        if self.resource is None:
            self.resource = resolve_resource(self.resource_key)
        result = process_volume(
            run, reconstruction, weighting=weighting, cancel=self.cancel, resource=self.resource,
            progress=lambda text: self.status.emit(self.path, text), **options,
        )
        if result.image.shape != reconstruction.image.shape or not np.isfinite(result.image).all():
            raise ValueError("SNRAware returned an invalid image.")
        source = reconstruction.image
        q_corrected = result.q_corrected
        if q_corrected is not None and (q_corrected.shape != source.shape or not np.isfinite(q_corrected).all()):
            raise ValueError("REDEEM returned an invalid Q-corrected image.")
        comparison = SnrawareComparison(result.image, ((label, result.qc),), raw=source, q_corrected=q_corrected)
        self._publish(key, comparison)
        return comparison

    def _fit_adc(self, b_values, results):
        self.status.emit(self.path, "SNRAware · fitting ADC map…")
        b, ordered = zip(*sorted(zip(b_values, results, strict=True), key=lambda entry: entry[0]))
        raw = fit_adc_map(tuple(item.raw for item in ordered), b).values_mm2_per_s
        corrected = tuple(item.q_corrected for item in ordered)
        q_map = None
        if all(volume is not None for volume in corrected):
            q_map = fit_adc_map(corrected, b).values_mm2_per_s
        adc = fit_adc_map(tuple(item.image for item in ordered), b).values_mm2_per_s
        reports = tuple(report for result in results for report in result.qc)
        self._publish("adc", SnrawareComparison(adc, reports, raw=raw, q_corrected=q_map))

    def _process_adc_stream(self, stream: AdcSnrawareStream) -> str:
        b_values, results, failures = [], [], []
        successful = False
        self.status.emit(self.path, "SNRAware · waiting for a completed b value…")
        for update in stream.updates(self.cancel):
            if isinstance(update, bool):
                successful = update
                break
            index, image = update
            volume = f"volume {index + 1} of {stream.total}"
            label = f"b = {image.central_b:.3f} s/mm²"
            self.status.emit(self.path, f"SNRAware · processing {volume}…")
            try:
                comparison = self._predict(
                    read_mrd(self.path), image.reconstruction, index, label, weighting=index,
                    allow_completed_weighting=True,
                )
            except Exception as error:
                if self.cancel.is_set():
                    return "SNRAware cancelled."
                reason = str(error) or type(error).__name__
                failure = f"{volume}: {reason}"
                failures.append(failure)
                self.status.emit(self.path, f"SNRAware unavailable for {failure}")
                continue
            b_values.append(image.central_b)
            results.append(comparison)
            remaining = "the next b value" if index + 1 < stream.total else "the acquisition to finish"
            self.status.emit(self.path, f"SNRAware · {volume} ready. Waiting for {remaining}…")

        if self.cancel.is_set():
            return "SNRAware cancelled."
        if failures:
            return f"SNRAware unavailable for {failures[0]}"
        if not successful:
            return "SNRAware · acquisition interrupted. Completed comparisons retained."
        if len(results) != stream.total:
            raise ValueError("SNRAware did not receive all ADC Map volumes.")
        self._fit_adc(b_values, results)
        return "SNRAware complete."

    def _process(self):
        self.status.emit(self.path, "SNRAware · preparing image data…")
        run = read_mrd(self.path)
        if run.status != "completed":
            raise ValueError("SNRAware requires a complete MRD.")
        sequence = run.header.measurement_information.sequence_name
        if sequence in ("rare", "dwi"):
            reconstruct = reconstruct_rare_mrd if sequence == "rare" else reconstruct_dwi_mrd
            reconstruction = reconstruct(run)
            if not self.cancel.is_set():
                self.status.emit(self.path, "SNRAware · processing image…")
                self._predict(run, reconstruction, 0, sequence.upper())
            return
        if sequence not in ("adc_map", "rapid"):
            raise ValueError(f"SNRAware does not support {sequence}.")

        images, metadata, _ = read_dwi_series_mrd(run, sequence_name=sequence)
        direction_ids = [entry["direction_id"] for entry in metadata["weightings"]] if sequence == "rapid" else None
        b_values = [image.central_b for image in images]
        results = []
        for index, image in enumerate(images):
            if self.cancel.is_set():
                return
            label = f"b = {image.central_b:.3f} s/mm²"
            if direction_ids is not None:
                direction = direction_ids[index]
                if direction == 0:
                    label += " · Start" if index == 0 else " · End"
                label = f"{direction_label(direction)} · {label}"
            self.status.emit(self.path, f"SNRAware · processing volume {index + 1} of {len(images)}…")
            results.append(self._predict(run, image.reconstruction, index, label, weighting=index))
        if self.cancel.is_set():
            return

        if direction_ids is None:
            self._fit_adc(b_values, results)
        else:
            self.status.emit(self.path, "SNRAware · fitting ADC maps…")
            raw_maps = analyze_rapid([item.raw for item in results], direction_ids, b_values).directional_maps
            denoised_maps = analyze_rapid([item.image for item in results], direction_ids, b_values).directional_maps
            corrected = [item.q_corrected for item in results]
            if all(volume is not None for volume in corrected):
                q_maps = analyze_rapid(corrected, direction_ids, b_values).directional_maps
            else:
                q_maps = (None,) * len(denoised_maps)
            stages = zip(raw_maps, q_maps, denoised_maps, strict=True)
            for direction, (raw, q_map, adc) in enumerate(stages, 1):
                reports = tuple(report for entry, result in zip(direction_ids, results, strict=True)
                                if entry in (0, direction) for report in result.qc)
                self._publish(f"adc-{direction}", SnrawareComparison(adc, reports, raw=raw, q_corrected=q_map))
