# L2 latency & bandwidth atlas — build

NVCC   ?= nvcc
ARCH   ?= native            # CUDA < 11.5: set to your SM, e.g. ARCH=sm_80
NVFLAGS := -O3 -std=c++14 -lineinfo -arch=$(ARCH)

BIN := l2_atlas

$(BIN): l2_atlas.cu
	$(NVCC) $(NVFLAGS) -o $@ $<

.PHONY: run plot ncu clean
run: $(BIN)
	./$(BIN)

plot:
	python plot.py

# hardware confirmation of the persistence mechanism
ncu: $(BIN)
	ncu --metrics lts__t_sector_hit_rate.pct,dram__bytes_read.sum,dram__bytes_write.sum \
	    --launch-count 8 ./$(BIN) --sections persist

clean:
	rm -f $(BIN) $(BIN).exe *.csv *.png
