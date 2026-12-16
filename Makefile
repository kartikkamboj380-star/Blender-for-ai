# KARTIK AI STUDIO -- developer entry points (see ./install.sh for first-time setup)
PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
EXT := $(shell $(PY) -c "import sysconfig,os;print(os.path.join(sysconfig.get_paths()['purelib']))" 2>/dev/null || echo .venv/lib/python3.11/site-packages)

.PHONY: help install native stubs test lint clean demo serve doctor bench

help:
	@echo "KARTIK AI STUDIO"
	@echo "  make install  - venv, bpy (real Blender), deps, stub libs"
	@echo "  make native   - build the C kernel extension"
	@echo "  make test     - run the full pytest suite"
	@echo "  make demo     - end-to-end cinematic clip render+encode"
	@echo "  make serve    - AI control API + web interface"
	@echo "  make doctor   - environment/hardware report"
	@echo "  make clean    - remove build outputs"

install:
	./install.sh

native:
	$(PY) setup.py build_ext --inplace
	@echo "built: $(wildcard kartik_native*.so)"

stubs:
	$(PY) scripts/bootstrap/make_stub_libs.py --out vendor/stublibs --probe

test:
	$(PY) -m pytest -q

bench:
	$(PY) scripts/bench.py

demo:
	$(PY) -m kartik.cli demo --out out/demo

serve:
	$(PY) -m kartik.cli serve --port 8712

doctor:
	$(PY) -m kartik.cli doctor

clean:
	rm -rf build dist *.egg-info kartik_native*.so out .pytest_cache
	find . -name '__pycache__' -type d -prune -exec rm -rf {} +
