#define _GNU_SOURCE
#include <dlfcn.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Preserve the absolute path identities expected by archived renderers.
   The trace records the physical paths beneath the restored input tree. */
struct prefix {
    const char *value;
    size_t length;
};

static struct prefix source_root, target_root, checkout_root, output_root, runtime_root;

static void invalid_configuration(void) {
    fputs("CREST relocation requires valid absolute source and target roots and narrow optional checkout, output, and runtime roots.\n", stderr);
    _exit(2);
}

static struct prefix configured_prefix(const char *value, int required) {
    if (value == NULL || value[0] == '\0') {
        if (required) invalid_configuration();
        return (struct prefix){NULL, 0};
    }
    size_t length = strlen(value);
    while (length > 1 && value[length - 1] == '/') --length;
    if (value[0] != '/' || length <= 1 || length >= PATH_MAX) invalid_configuration();

    size_t start = 1, index;
    for (index = 1; index <= length; ++index) {
        if (index != length && value[index] != '/') continue;
        size_t size = index - start;
        if (size == 0 || (size == 1 && value[start] == '.') ||
            (size == 2 && value[start] == '.' && value[start + 1] == '.')) {
            invalid_configuration();
        }
        start = index + 1;
    }
    return (struct prefix){value, length};
}

static int under(const char *path, struct prefix parent) {
    return parent.length != 0 && strncmp(path, parent.value, parent.length) == 0 &&
           (path[parent.length] == '/' || path[parent.length] == '\0');
}

#define LITERAL_PREFIX(value) ((struct prefix){(value), sizeof(value) - 1})

__attribute__((constructor))
static void init(void) {
    source_root = configured_prefix(getenv("CREST_LEGACY_DATA_ROOT"), 1);
    target_root = configured_prefix(getenv("CREST_RESTORE_BASE"), 1);
    checkout_root = configured_prefix(getenv("CREST_FINAL_REPO"), 0);
    output_root = configured_prefix(getenv("CREST_DRAW_RUN"), 0);
    runtime_root = configured_prefix(getenv("CREST_RUNTIME_ROOT"), 0);

    if (under(source_root.value, target_root) ||
        under(source_root.value, checkout_root) || under(target_root.value, checkout_root) ||
        under(source_root.value, output_root) || under(target_root.value, output_root) ||
        under(source_root.value, runtime_root) || under(target_root.value, runtime_root)) {
        invalid_configuration();
    }
}

static const char *read_only(const char *path, int write_mode) {
    if (!write_mode) return path;
    errno = EROFS;
    return NULL;
}

static const char *translate(const char *path, char mapped[PATH_MAX], int write_mode) {
    if (path == NULL || under(path, output_root)) return path;
    if (under(path, checkout_root) || under(path, target_root) || under(path, runtime_root))
        return read_only(path, write_mode);
    if (!under(path, source_root)) return path;

    const char *tail = path + source_root.length;
    if (under(tail, LITERAL_PREFIX("/miniconda3")) ||
        under(tail, LITERAL_PREFIX("/RARECELL/rarecell_env")) ||
        (under(tail, LITERAL_PREFIX("/RARECELL/benchmark/envs")) &&
         (strstr(tail, "/fonts/") || strstr(tail, "/fontconfig/")))) {
        return read_only(path, write_mode);
    }
    if (!under(tail, LITERAL_PREFIX("/RARECELL")) &&
        !under(tail, LITERAL_PREFIX("/CREST_repository_audit")))
        return path;
    if (read_only(path, write_mode) == NULL) return NULL;

    size_t length = strlen(tail);
    if (target_root.length + length >= PATH_MAX) {
        errno = ENAMETOOLONG;
        return NULL;
    }
    memcpy(mapped, target_root.value, target_root.length);
    memcpy(mapped + target_root.length, tail, length + 1);
    return mapped;
}

static int needs_mode(int flags) {
    return (flags & O_CREAT) || ((flags & O_TMPFILE) == O_TMPFILE);
}
static int writes(int flags) {
    return (flags & (O_WRONLY|O_RDWR|O_CREAT|O_TRUNC|O_APPEND)) || needs_mode(flags);
}

#define OPEN(symbol) \
int symbol(const char *path, int flags, ...) { \
    char mapped[PATH_MAX]; const char *translated=translate(path,mapped,writes(flags)); \
    if (path && !translated) return -1; \
    int (*real)(const char*,int,...)=dlsym(RTLD_NEXT,#symbol); \
    if (!needs_mode(flags)) return real(translated,flags); \
    va_list args; va_start(args,flags); mode_t mode=va_arg(args,mode_t); va_end(args); \
    return real(translated,flags,mode); \
}
#define OPENAT(symbol) \
int symbol(int dirfd, const char *path, int flags, ...) { \
    char mapped[PATH_MAX]; const char *translated=translate(path,mapped,writes(flags)); \
    if (path && !translated) return -1; \
    int (*real)(int,const char*,int,...)=dlsym(RTLD_NEXT,#symbol); \
    if (!needs_mode(flags)) return real(dirfd,translated,flags); \
    va_list args; va_start(args,flags); mode_t mode=va_arg(args,mode_t); va_end(args); \
    return real(dirfd,translated,flags,mode); \
}
#define OPEN_FIXED(symbol) \
int symbol(const char *path, int flags) { \
    char mapped[PATH_MAX]; const char *translated=translate(path,mapped,writes(flags)); \
    if (path && !translated) return -1; \
    int (*real)(const char*,int)=dlsym(RTLD_NEXT,#symbol); \
    return real(translated,flags); \
}
#define OPENAT_FIXED(symbol) \
int symbol(int dirfd,const char *path,int flags) { \
    char mapped[PATH_MAX]; const char *translated=translate(path,mapped,writes(flags)); \
    if (path && !translated) return -1; \
    int (*real)(int,const char*,int)=dlsym(RTLD_NEXT,#symbol); \
    return real(dirfd,translated,flags); \
}
#define FOPEN(symbol) \
FILE *symbol(const char *path, const char *type) { \
    char mapped[PATH_MAX]; const char *translated=translate(path,mapped,type && strpbrk(type,"aw+") != NULL); \
    if (path && !translated) return NULL; \
    FILE *(*real)(const char*,const char*)=dlsym(RTLD_NEXT,#symbol); \
    return real(translated,type); \
}
#define STAT(symbol,type) \
int symbol(const char *path,struct type *out) { \
    char mapped[PATH_MAX]; const char *translated=translate(path,mapped,0); \
    if (path && !translated) return -1; \
    int (*real)(const char*,struct type*)=dlsym(RTLD_NEXT,#symbol); \
    return real(translated,out); \
}
#define XSTAT(symbol,type) \
int symbol(int v,const char *path,struct type *out) { \
    char mapped[PATH_MAX]; const char *translated=translate(path,mapped,0); \
    if (path && !translated) return -1; \
    int (*real)(int,const char*,struct type*)=dlsym(RTLD_NEXT,#symbol); \
    return real(v,translated,out); \
}
#define XSTATAT(symbol,type) \
int symbol(int v,int dirfd,const char *path,struct type *out,int flags) { \
    char mapped[PATH_MAX]; const char *translated=translate(path,mapped,0); \
    if (path && !translated) return -1; \
    int (*real)(int,int,const char*,struct type*,int)=dlsym(RTLD_NEXT,#symbol); \
    return real(v,dirfd,translated,out,flags); \
}

OPEN(open)
OPEN(open64)
OPENAT(openat)
OPENAT(openat64)
OPEN_FIXED(__open_2)
OPEN_FIXED(__open64_2)
OPENAT_FIXED(__openat_2)
OPENAT_FIXED(__openat64_2)
FOPEN(fopen)
FOPEN(fopen64)
XSTAT(__xstat,stat)
XSTAT(__xstat64,stat64)
XSTAT(__lxstat,stat)
XSTAT(__lxstat64,stat64)
XSTATAT(__fxstatat,stat)
XSTATAT(__fxstatat64,stat64)

int access(const char *path,int mode) {
    char mapped[PATH_MAX]; const char *p=translate(path,mapped,0);
    if(path && !p)return -1;
    int (*real)(const char*,int)=dlsym(RTLD_NEXT,"access");
    return real(p,mode);
}
int faccessat(int fd,const char *path,int mode,int flags) {
    char mapped[PATH_MAX]; const char *p=translate(path,mapped,0);
    if(path && !p)return -1;
    int (*real)(int,const char*,int,int)=dlsym(RTLD_NEXT,"faccessat");
    return real(fd,p,mode,flags);
}
ssize_t readlink(const char *path,char *out,size_t size) {
    char mapped[PATH_MAX]; const char *p=translate(path,mapped,0);
    if(path && !p)return -1;
    ssize_t (*real)(const char*,char*,size_t)=dlsym(RTLD_NEXT,"readlink");
    return real(p,out,size);
}
ssize_t readlinkat(int fd,const char *path,char *out,size_t size) {
    char mapped[PATH_MAX]; const char *p=translate(path,mapped,0);
    if(path && !p)return -1;
    ssize_t (*real)(int,const char*,char*,size_t)=dlsym(RTLD_NEXT,"readlinkat");
    return real(fd,p,out,size);
}
DIR *opendir(const char *path) {
    char mapped[PATH_MAX]; const char *p=translate(path,mapped,0);
    if(path && !p)return NULL;
    DIR *(*real)(const char*)=dlsym(RTLD_NEXT,"opendir");
    return real(p);
}
int chdir(const char *path) {
    char mapped[PATH_MAX]; const char *p=translate(path,mapped,0);
    if(path && !p)return -1;
    int (*real)(const char*)=dlsym(RTLD_NEXT,"chdir");
    return real(p);
}


char *realpath(const char *path,char *out) {
    char mapped[PATH_MAX],resolved[PATH_MAX];
    const char *p=translate(path,mapped,0);
    if(path && !p)return NULL;
    char *(*real)(const char*,char*)=dlsym(RTLD_NEXT,"realpath");
    if(p==path) return real(path,out);
    if(!real(p,resolved)) return NULL;
    size_t tail_len=strlen(resolved);
    if(under(resolved, target_root)) {
        const char *tail = resolved + target_root.length;
        tail_len = strlen(tail);
        if (source_root.length + tail_len >= PATH_MAX) {
            errno = ENAMETOOLONG;
            return NULL;
        }
        if (out == NULL) out = malloc(source_root.length + tail_len + 1);
        if (out == NULL) return NULL;
        memcpy(out, source_root.value, source_root.length);
        memcpy(out + source_root.length, tail, tail_len + 1);
    } else {
        if(out==NULL) out=malloc(tail_len+1);
        if(out==NULL) return NULL;
        memcpy(out,resolved,tail_len+1);
    }
    return out;
}
