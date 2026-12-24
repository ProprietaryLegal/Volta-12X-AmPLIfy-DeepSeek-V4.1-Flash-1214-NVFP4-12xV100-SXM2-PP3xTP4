// cores.c: under an MPS thread limit a card reports fewer cores (76 of 80 at 97 %), and cuBLAS and torch's random numbers choose by that number, so the same product
// rounds differently. This library, loaded first (LD_PRELOAD), answers that one question with V41_CARD_CORES and leaves every other call alone.
// Every CUDA library asks the driver through cuGetProcAddress or dlsym; both hand out `attribute` below for cuDeviceGetAttribute.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define CORES 16  // CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT
typedef int (*Attribute)(int*, int, int);
typedef int (*Address2)(const char*, void**, int, unsigned long long, void*);
typedef int (*Address1)(const char*, void**, int, unsigned long long);
static atomic_flag told = ATOMIC_FLAG_INIT;
static Attribute real_attribute;
static Address2 real_address2;
static Address1 real_address1;
static void* find(void* handle, const char* name) {
  static void* (*real)(void*, const char*);
  if (!real) real = (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
  if (!real) real = (void* (*)(void*, const char*))dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");
  if (!real) { fputs("cores: no dlsym\n", stderr); abort(); }
  return real(handle, name);
}
static int attribute(int* value, int which, int card) {
  const int code = real_attribute(value, which, card);
  if (which == CORES && !code) {
    const char* want = getenv("V41_CARD_CORES");
    const int cores = want ? atoi(want) : 0;
    if (cores < *value) { fprintf(stderr, "cores: V41_CARD_CORES=%s but the card reports %d\n", want ? want : "(unset)", *value); abort(); }
    if (!atomic_flag_test_and_set(&told)) fprintf(stderr, "V41_CARD_CORES: process %d: the driver reports %d cores, every library is told %d\n", (int)getpid(), *value, cores);
    *value = cores;
  }
  return code;
}
static int address2(const char*, void**, int, unsigned long long, void*);
static int address1(const char*, void**, int, unsigned long long);
// What the driver hands out under `name`; `version` is the CUDA version the caller asked for. The runtime asks cuGetProcAddress for cuGetProcAddress itself and then uses that.
static void* swap(const char* name, void* found, int version) {
  if (!found) return found;
  if (!strcmp(name, "cuDeviceGetAttribute")) { real_attribute = (Attribute)found; return (void*)attribute; }
  if (!strcmp(name, "cuGetProcAddress_v2") || (!strcmp(name, "cuGetProcAddress") && version >= 12000)) { real_address2 = (Address2)found; return (void*)address2; }
  if (!strcmp(name, "cuGetProcAddress")) { real_address1 = (Address1)found; return (void*)address1; }
  return found;
}
static int address2(const char* name, void** out, int version, unsigned long long flags, void* status) {
  const int code = real_address2(name, out, version, flags, status);
  if (!code && out) *out = swap(name, *out, version);
  return code;
}
static int address1(const char* name, void** out, int version, unsigned long long flags) {
  const int code = real_address1(name, out, version, flags);
  if (!code && out) *out = swap(name, *out, version);
  return code;
}
void* dlsym(void* handle, const char* name) { return swap(name, find(handle, name), 0); }  // the driver's plain cuGetProcAddress has four arguments
