from contract import MyDataset

import contraqctor.qc as qc

my_dataset = MyDataset(r"path_to_data")
behavior = my_dataset.behavior

harp_behavior = behavior.harp_behavior
harp_sniff_detector = behavior.harp_sniff_detector
clock_generator = behavior.harp_clock_generator
harp_behavior_commands = behavior.harp_commands.harp_behavior
harp_sniff_detector_commands = behavior.harp_commands.harp_sniff_detector
clock_generator_commands = behavior.harp_commands.harp_clock_generator
is_stopped = behavior.is_stopped
camera_test = my_dataset.behavior_videos

# Load everything once; absent optional streams are not errors.
my_dataset.load_all()
errors = my_dataset.collect_errors()

# Streams that are expected to be absent can be listed with walk().
absent = [s.resolved_name for s in my_dataset.walk() if s.is_absent]
print(f"Absent optional streams: {absent}")

with qc.elevated_skips(False):
    runner = qc.Runner()
    runner.add_suite(qc.harp.HarpDeviceTestSuite(harp_behavior, harp_behavior_commands))
    runner.add_suite(qc.harp.HarpDeviceTestSuite(harp_sniff_detector, harp_sniff_detector_commands))
    runner.add_suite(qc.harp.HarpDeviceTestSuite(clock_generator, clock_generator_commands))
    runner.add_suite(qc.csv.CsvTestSuite(is_stopped))
    runner.add_suite(qc.harp.HarpHubTestSuite(clock_generator, [harp_behavior, harp_sniff_detector]))
    runner.add_suite(qc.harp.HarpSniffDetectorTestSuite(harp_sniff_detector))
    runner.add_suite(qc.camera.CameraTestSuite(camera_test.face_camera))
    runner.add_suite(qc.contract.ContractTestSuite(errors, exclude=[e.data_stream for e in errors]))
    results = runner.run_all_with_progress(render_context=False)
