#include <string.h>
void *memcpy(void *d, const void *s, size_t n) {
  unsigned char *to = d; const unsigned char *from = s;
  for (size_t i=0; i<n; ++i) to[i]=from[i];
  return d;
}
void *memset(void *d, int v, size_t n) {
  unsigned char *to=d;
  for (size_t i=0; i<n; ++i) to[i]=(unsigned char)v;
  return d;
}
int memcmp(const void *a, const void *b, size_t n) {
  const unsigned char *x=a, *y=b;
  for (size_t i=0; i<n; ++i) if (x[i]!=y[i]) return (int)x[i]-(int)y[i];
  return 0;
}
size_t strlen(const char *s) { size_t n=0; while(s[n]) ++n; return n; }
void __aeabi_memcpy(void *d, const void *s, size_t n) { memcpy(d,s,n); }
void __aeabi_memcpy4(void *d, const void *s, size_t n) { memcpy(d,s,n); }
void __aeabi_memclr(void *d, size_t n) { memset(d,0,n); }
void __aeabi_memclr4(void *d, size_t n) { memset(d,0,n); }
void __aeabi_memset(void *d, size_t n, int v) { memset(d,v,n); }
/* C-only application: no constructors or dynamically allocated objects. */
void __libc_init_array(void) {}
