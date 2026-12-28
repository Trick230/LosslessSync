// MIT License, as the rest of LosslessSync (see LICENSE).
// A stand-in for fxc.exe (the Windows SDK's shader compiler, which xwin does not ship): GPUI's
// build script runs it as `fxc /T target /E entry /Fo out [/Od /Zi /O3] in.hlsl`. This calls
// D3DCompile from the system's d3dcompiler_47.dll instead. `lls ui-build` builds it into bin/.
#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct ID3DBlob_ { struct V { void* q; void* a; void* r; void* (*GetBufferPointer)(void*); SIZE_T (*GetBufferSize)(void*); } *v; } Blob;
typedef HRESULT (WINAPI *PF)(LPCVOID, SIZE_T, LPCSTR, const void*, void*, LPCSTR, LPCSTR, UINT, UINT, Blob**, Blob**);
int main(int c, char** a) {
  const char *t=0,*e=0,*o=0,*in=0; UINT fl=0;
  for (int i=1;i<c;i++){
    if(!strcmp(a[i],"/T")&&i+1<c)t=a[++i]; else if(!strcmp(a[i],"/E")&&i+1<c)e=a[++i]; else if(!strcmp(a[i],"/Fo")&&i+1<c)o=a[++i];
    else if(!strcmp(a[i],"/Od"))fl|=1<<2; else if(!strcmp(a[i],"/Zi"))fl|=1<<0; else if(!strcmp(a[i],"/O3"))fl|=1<<15;
    else if(a[i][0]!='/')in=a[i];
  }
  if(!t||!e||!o||!in){fprintf(stderr,"usage: fxc /T target /E entry /Fo out [/Od /Zi /O3] input\n");return 1;}
  HMODULE m=LoadLibraryExA("d3dcompiler_47.dll",NULL,LOAD_LIBRARY_SEARCH_SYSTEM32); if(!m){fprintf(stderr,"no d3dcompiler_47\n");return 1;}
  PF f=(PF)GetProcAddress(m,"D3DCompile"); if(!f){fprintf(stderr,"no D3DCompile\n");return 1;}
  FILE* fp=fopen(in,"rb"); if(!fp){fprintf(stderr,"open %s\n",in);return 1;}
  fseek(fp,0,SEEK_END); long n=ftell(fp); fseek(fp,0,SEEK_SET);
  char* s=malloc(n>0?n:1); if(!s||n<0||fread(s,1,n,fp)!=(size_t)n){fprintf(stderr,"read %s\n",in);return 1;}
  fclose(fp);
  Blob *code=0,*err=0;
  HRESULT h=f(s,n,in,0,0,e,t,fl,0,&code,&err);
  if(err) fwrite(err->v->GetBufferPointer(err),1,err->v->GetBufferSize(err),stderr);
  if(FAILED(h)||!code) return 1;
  fp=fopen(o,"wb"); if(!fp){fprintf(stderr,"write %s\n",o);return 1;}
  size_t k=code->v->GetBufferSize(code);
  if(fwrite(code->v->GetBufferPointer(code),1,k,fp)!=k||fclose(fp)){fprintf(stderr,"write %s\n",o);return 1;}
  return 0;
}
