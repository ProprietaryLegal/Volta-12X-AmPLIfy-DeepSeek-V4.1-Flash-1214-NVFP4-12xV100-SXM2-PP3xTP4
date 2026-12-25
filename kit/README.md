# The kits: history

Each folder is one release's changes to the engine, as a set of whole files with a `MANIFEST`. **Nothing here is needed to run the build**: the engine with all of
it applied is in [`../engine/src`](../engine/src), the kernels in [`../kernels`](../kernels). Kits 9X to 11 and 23 lack some files here (their `MANIFEST` still names them), so do not
try to assemble an engine from this folder. The build scripts in `PP3KIT23-over-cut/lib` are the ones of that release and are replaced by
[`../kernels/build.py`](../kernels/build.py). The [page of kit 23](PP3KIT23-over-cut/README.md) explains the switches that serve.
