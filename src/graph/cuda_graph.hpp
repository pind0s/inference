#pragma once
#include "util/non_copyable.hpp"
#include <cuda/stream>
#include <cuda_runtime_api.h>
#include <utility>

namespace inference::graph {
    class CudaGraph : base::NonCopyable {
    public:
        explicit CudaGraph(const cuda::stream_ref stream) noexcept : stream_(stream) { }

        ~CudaGraph() {
            if (exec_ != nullptr) {
                cudaGraphExecDestroy(exec_);
            }
        }

        void start_capture() {
            cudaStreamBeginCapture(stream_.get(), cudaStreamCaptureModeGlobal);
        }

        void end_capture() {
            cudaGraph_t graph = nullptr;
            cudaStreamEndCapture(stream_.get(), &graph);
            cudaGraphInstantiate(&exec_, graph, 0);
            cudaGraphDestroy(graph);
        }

        void replay() const {
            cudaGraphLaunch(exec_, stream_.get());
        }

    private:
        cuda::stream_ref stream_;
        cudaGraphExec_t exec_ = nullptr;
    };
} // namespace inference::graph
