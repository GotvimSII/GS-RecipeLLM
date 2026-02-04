# GS-RecipeLLM

A _simple [llama.cpp](https://github.com/ggml-org/llama.cpp) wrapper_ written in [Zig](https://ziglang.org/), _intended_ to be used with a **[ROCm](https://rocm.docs.amd.com/en/latest/)** backend.

---

### How to use?

0. Download and set up ROCm (including the [SDK](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/install-methods/package-manager/package-manager-ubuntu.html#rocm-developer-packages))
1. Clone [llama.cpp](https://github.com/ggml-org/llama.cpp) and [build it for ROCm](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#hip)
- **NOTE:** Remember the location of the built libraries (**libllama, libggml, libggml-hip**)
2. Clone this repository and build it
```shell
git clone https://github.com/GotvimSII/GS-RecipeLLM.git
cd GS-RecipeLLM/
zig build -DLLAMA_CPP_DIR=/path/to/llama.cpp -DROCM_DIR=/path/to/rocm
```
3. Run the executable with `-h` or without any arguments to see how to configure it

---

#### Credits to:
- the entire team @ [**llama.cpp**](https://github.com/ggml-org/llama.cpp) - without their work, this project would **NOT** exist;
- [**karlseguin**](https://github.com/karlseguin) for developing the [http.zig](https://github.com/karlseguin/http.zig) HTTP server library;

---

##### Report any issues in the dedicated for that tab and ⭐ the project if you liked it :)!