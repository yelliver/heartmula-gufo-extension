# HeartMuLa song generation: a Llama-style language model over HeartCodec
# tokens and the HeartCodec decoder, style tags and lyrics to stereo audio.

gufo_extension_target(
  NAME gufo_heartmula
  SOURCES
    checkpoint.cpp
    codec.cpp
    config.cpp
    extension.cpp
    language_model.cpp
    protocol.cpp
    sampler.cpp
    tokenizer.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    ICU::uc
)

if(TARGET gufo_heartmula)
  target_include_directories(gufo_heartmula PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>"
  )
endif()

gufo_extension_target(
  NAME gufo_heartmula_hip
  SOURCES
    hip/hip_ops.cpp
    provider.cpp
  LINK_LIBRARIES
    gufo_heartmula
    gufo_ext_runtime
    hip::host
    roc::hipblas
    roc::hipblaslt
)

if(TARGET gufo_heartmula_hip)
  gufo_extension_hip_sources(gufo_heartmula_hip
    SOURCES
      hip/kernels.hip
  )
  target_compile_definitions(gufo_heartmula_hip PUBLIC ENGINE_ENABLE_HIP=1)
endif()

# gufo_ext_runtime only declares the public services; the test executables
# link the implementations themselves, the way the link contracts intend.
gufo_extension_target(
  NAME heartmula_cpu_test
  SOURCES
    tests/cpu_test.cpp
  LINK_LIBRARIES
    gufo_heartmula
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET heartmula_cpu_test)
  add_test(NAME heartmula.cpu COMMAND heartmula_cpu_test)
  set_tests_properties(heartmula.cpu PROPERTIES LABELS "heartmula;cpu")
endif()

# Needs the released tokenizer.json (HEARTMULA_TOKENIZER_DIR); exits 77
# without it. The expected ids come from Hugging Face tokenizers.
gufo_extension_target(
  NAME heartmula_tokenizer_test
  SOURCES
    tests/tokenizer_test.cpp
  LINK_LIBRARIES
    gufo_heartmula
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET heartmula_tokenizer_test)
  add_test(NAME heartmula.tokenizer COMMAND heartmula_tokenizer_test
    "${GUFO_EXTENSION_BUILD_ROOT}/reference/prompt_cases.json")
  set_tests_properties(heartmula.tokenizer PROPERTIES
    LABELS "heartmula;cpu;external-model"
    SKIP_RETURN_CODE 77)
endif()

# Every GPU operator against its CPU twin; needs a GPU but no model files.
gufo_extension_target(
  NAME heartmula_hip_ops_test
  SOURCES
    tests/hip_ops_test.cpp
    tests/support/cpu_ops.cpp
  LINK_LIBRARIES
    gufo_heartmula
    gufo_heartmula_hip
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    hip::host
)

if(TARGET heartmula_hip_ops_test)
  add_test(NAME heartmula.hip_ops COMMAND heartmula_hip_ops_test)
  set_tests_properties(heartmula.hip_ops PROPERTIES
    LABELS "heartmula;hip;gfx1151"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE)
endif()

# The codec against upstream's recorded stages, on the GPU when there is one.
# On the CPU it needs a CBLAS to finish in reasonable time: define
# HEARTMULA_CBLAS as its header.
if(ENGINE_ENABLE_HIP)
  set(_heartmula_oracle_sources)
  set(_heartmula_oracle_libs gufo_heartmula_hip gufo_ext_hip hip::host)
else()
  set(_heartmula_oracle_sources tests/support/cpu_ops.cpp)
  set(_heartmula_oracle_libs)
endif()
gufo_extension_target(
  NAME heartmula_codec_oracle_test
  SOURCES
    tests/codec_oracle_test.cpp
    ${_heartmula_oracle_sources}
  LINK_LIBRARIES
    gufo_heartmula
    ${_heartmula_oracle_libs}
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET heartmula_codec_oracle_test)
  add_test(NAME heartmula.codec_oracle COMMAND heartmula_codec_oracle_test)
  set_tests_properties(heartmula.codec_oracle PROPERTIES
    LABELS "heartmula;hip;gfx1151;external-model;slow"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE)
endif()

# The language model against upstream, on a tiny random checkpoint or on the
# released one.
gufo_extension_target(
  NAME heartmula_lm_oracle_test
  SOURCES
    tests/lm_oracle_test.cpp
    ${_heartmula_oracle_sources}
  LINK_LIBRARIES
    gufo_heartmula
    ${_heartmula_oracle_libs}
    gufo_ext_runtime
    gufo_ext_core
)

if(TARGET heartmula_lm_oracle_test)
  add_test(NAME heartmula.lm_oracle COMMAND heartmula_lm_oracle_test)
  set_tests_properties(heartmula.lm_oracle PROPERTIES
    LABELS "heartmula;hip;gfx1151;external-model"
    SKIP_RETURN_CODE 77
    RUN_SERIAL TRUE)
endif()

# Windows: the HIP runtime DLLs are staged next to gufo.exe in the build root,
# while the tests may live elsewhere. Without them on PATH a test dies with
# 0xC0000135 before it prints anything.
if(WIN32)
  foreach(_heartmula_gpu_test IN ITEMS hip_ops codec_oracle lm_oracle)
    if(TEST heartmula.${_heartmula_gpu_test})
      set_tests_properties(heartmula.${_heartmula_gpu_test} PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${CMAKE_BINARY_DIR}")
    endif()
  endforeach()
endif()

# Source extensions own installation of their additional data and notices.
install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  DESTINATION share/licenses/gufo/extensions/heartmula)
