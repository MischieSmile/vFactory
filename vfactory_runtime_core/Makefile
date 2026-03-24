.PHONY: install setup dev clean doctor help

install:
	bash install/install_python.sh

setup:
	bash install/setup_server.sh

dev:
	bash install/install_python.sh

clean:
	rm -rf runs/temp/* runs/cache/*
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

doctor:
	vfactory doctor

help:
	vfactory --help
