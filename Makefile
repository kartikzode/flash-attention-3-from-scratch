# Nothing runs locally: the local machine only compiles, every run happens on Modal.
#
# Each lesson's .cu declares its GPU on a line `// target: A100` or `// target: H100`.
# A100 lessons compile for sm_80, H100 lessons for sm_90a (WGMMA / setmaxnreg need the "a").
#
# make                                   compile-check every lesson for its target arch
# make L=00_gemm_baselines/gemm          compile-check one lesson
# make sass L=00_gemm_baselines/gemm     dump SASS
# make ptx  L=00_gemm_baselines/gemm     dump PTX
# make modal     L=00_gemm_baselines/gemm [ARGS=4096]                 run on the lesson's Modal GPU
# make modal-ncu L=00_gemm_baselines/gemm [ARGS=4096] [KERNEL=regex]  same + Nsight Compute
# ARCH=sm_90a / GPU=H100 override the lesson's target.

NVCC      ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo -Xptxas=-v
LDLIBS    := -lcublas -lcuda
PY        := .venv/bin/python

# target GPU of a lesson source -> its arch, unless ARCH is given
gpu_of  = $(shell sed -n 's|^// target: *\([A-Za-z0-9-]*\).*|\1|p' $(1) | head -1)
arch_of = $(or $(ARCH),$(if $(filter A100%,$(or $(GPU),$(call gpu_of,$(1)))),sm_80,sm_90a))

SRCS := $(if $(L),lessons/$(L).cu,$(wildcard lessons/*/*.cu))
BIN  := bin$(if $(ARCH),-$(ARCH),$(if $(GPU),-$(GPU)))
BINS := $(patsubst lessons/%.cu,$(BIN)/%,$(SRCS))

all: $(BINS)

$(BIN)/%: lessons/%.cu $(wildcard common/*.cuh)
	@mkdir -p $(dir $@)
	$(NVCC) $(NVCCFLAGS) -arch=$(call arch_of,$<) -Icommon $< -o $@ $(LDLIBS)

sass: $(BIN)/$(L)
	cuobjdump -sass $< | less

ptx: lessons/$(L).cu
	$(NVCC) $(NVCCFLAGS) -arch=$(call arch_of,$<) -Icommon -ptx $< -o - | less

BINARGS = $(if $(ARGS),-- $(ARGS))
GPUFLAG = $(if $(GPU),--gpu $(GPU))

modal: $(BIN)/$(L)
	$(PY) -m tools.gpu run $(L) $(GPUFLAG) $(BINARGS)

modal-ncu: $(BIN)/$(L)
	$(PY) -m tools.gpu run $(L) --ncu $(GPUFLAG) $(if $(KERNEL),--kernel '$(KERNEL)') $(BINARGS)

clean:
	rm -rf bin bin-*

.PHONY: all sass ptx modal modal-ncu clean
