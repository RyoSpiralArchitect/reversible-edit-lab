The first model acquisition ended before downloading tensor data because the
local runtime defaults to offline mode. The next acquisition enabled network
access for the six pinned files and verified the model digest and size.

The first CPU calibration finished the covariance calculation and wrote its
summary before provenance serialization failed: AttributeError: 'str' object
has no attribute 'open'. The driver passed __file__ as a string to the shared
Path-based hashing helper. The failed local covariance, summary, and stderr
are retained in scratch. Both manifest-writing calls now wrap __file__ in Path.
No panel cell had started. The rerun uses the original frozen numerical settings.

The calibration completed on rerun at source 5b1a686. Its layer 17 covariance
NPZ and the NPZ from the first attempt both have SHA-256
8c6d02afbe8ae99d77a11ee0b378dc1d5eae04fd4d6cebf60d3d8535f0b46607.
A duplicate launch hit the existing calibration directory and terminated before
numerical work. Its stderr replaced the successful recalibration's console log;
the successful calibration manifests, raw covariance and original failed
attempt's log remain available. One serial sequence advanced to FP32 and BF16.
