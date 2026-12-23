// Per-target gathers use a stable ordering. No floating point atomic additions.
// All column indices refer to independent movies. No condition metadata.
extern "C" __global__ void step(
    int N,int B,int mode,int store,int slot,int frame,int sub,int P,int H,
    const int *__restrict__ off,const int *__restrict__ pre,const float *__restrict__ weight,const int *__restrict__ mask,
    const int *__restrict__ order,const int *__restrict__ info,const float *__restrict__ gain,
    const float *__restrict__ input,const unsigned char *__restrict__ prior,unsigned char *out,
    float *v,float *e,float *i,unsigned char *r,
    float *tape,float *path,float *counts,float *spikes,float *monitor,
    unsigned int *invalid,float pilot,float *scratch) {
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=N*B) return;
    int row=order[u/B], col=u%B, j=row*B+col, Q=N*B;
    int pool=info[row*4]>>3;
    int flags=info[row*4], d=info[row*4+1], p=info[row*4+2], h=info[row*4+3];
    if(flags&1){out[j]=0;return;}
    float ae=0,ai=0, net=0;
    if(!mode && off[row+1]-off[row]>128){ae=scratch[j];ai=scratch[j+Q];}else{
    #pragma unroll 8
    for(int m=off[row];m<off[row+1];++m){
        int a=pre[m];
        float z=a<0?input[(-a-1)*B+col]*.001f:float(prior[a*B+col]);
        float w=weight[m];
        if(mode){net=fmaf(z,w,net);continue;}
        int c=mask[m];
        float val=z*fabsf(w);
        if(c){
            val*=gain[7+c];
            if(store) path[(((slot*4+c-1)*2+(w<0))*P+p)*B+col]+=val;
        }
        if(w>0) ae+=val;
        else ai+=val;
    }
    }
    float old=v[j],cur,ee,ii;
    int locked=r[j]>0;
    float scale=(flags&2)?5.f:1.f;
    if(!mode){
        float pe=ae*(1.54f*scale/52.f)*gain[pool];
        float pi=ai*(1.54f*scale/18.f)*gain[4+pool];
        ee=e[j]+pe; ii=i[j]+pi;
        float k=1.f+ee+ii;
        float eq=(-52.f-70.f*ii)/k;
        cur=eq+(old-eq)*expf(-k*(.05f/gain[12+pool]));
        if(!(isfinite(cur)&&isfinite(ee)&&isfinite(ii)&&cur>=-70.01f&&cur<=.01f&&ee>=0&&ii>=0)) atomicOr(invalid,1);
        if(store){
            float* t=tape+slot*7*Q+j;
            t[0]=old;t[Q]=ee;t[2*Q]=ii;t[3*Q]=pe;t[4*Q]=pi;
            t[5*Q]=cur;t[6*Q]=locked;
        }
        if(locked) cur=-52.f;
    }else{
        ee=e[j]+net*(.000275f*5.6f)*scale;
        ii=0;
        cur=-.052f+(old+.052f)*.951229424500714f;
        cur+=ee*.0441662238075774f;
        if(locked)cur=-.052f;
        if(!isfinite(cur))atomicOr(invalid,2);
    }
    float threshold=-52.f+7.f*sqrtf(gain[16+pool]);
    bool fired=!locked && cur>(mode?(-.045f+(d>=0?pilot:0.f)):threshold);
    out[j]=fired;
    r[j]=fired?((flags&4)?0:2):(locked?r[j]-1:0);
    v[j]=fired?(mode?-.052f:-52.f):cur;
    e[j]=fired?0.f:ee*.8187307530779818f;
    i[j]=fired?0.f:ii*.8187307530779818f;
    if(fired) counts[(frame/50)*Q+j]+=1.f;
    if(d>=0 && fired) spikes[(frame*25+d)*B+col]+=1.f;
    if(!store){
        if(v[j]<monitor[j])monitor[j]=v[j];
        if(v[j]>monitor[Q+j])monitor[Q+j]=v[j];
        if(d>=0){
            float *z=monitor+2*Q+((frame*25+d)*B+col)*3;
            z[0]+=v[j];z[1]+=mode?net:ae;z[2]+=ai;
        }
        if(h>=0 && fired)monitor[2*Q+450*25*B*3+(frame*H+h)*B+col]+=1.f;
    }
}

// Analytic VJP of the hard forward step with the snnTorch fast-sigmoid surrogate.
// ge and gi from the following time point contain dL/d(pre-decay conductance).
extern "C" __global__ void adjoint(
    int N,int B,int slot,int frame,int P,const int *__restrict__ off,const int *__restrict__ post,
    const float *__restrict__ coeff,const int *__restrict__ order,const int *__restrict__ info,const float *__restrict__ gain,
    const float *__restrict__ tape,const float *__restrict__ path,const float *__restrict__ external,const float *__restrict__ excess,
    float *gv,const float *__restrict__ future,float *now,float *loggrad,float *partial,float *scratch){
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=N*B)return;
    int row=order[u/B],col=u%B,j=row*B+col,Q=N*B;
    int pool=info[row*4]>>3;
    int flags=info[row*4],d=info[row*4+1],p=info[row*4+2];
    if(flags&1){now[j]=now[Q+j]=0.f;return;}
    float ds=excess[(frame/50)*Q+j];
    if(d>=0)ds+=external[(frame*25+d)*B+col];
    if(slot<39 && off[row+1]-off[row]>128)ds=scratch[j];
    else if(slot<39){
        #pragma unroll 8
        for(int m=off[row];m<off[row+1];++m)
            ds+=coeff[m]*future[post[m]*B+col];
    }
    const float *__restrict__ t=tape+slot*7*Q+j;
    float old=t[0],ee=t[Q],ii=t[2*Q],cur=t[5*Q];
    float gap=7.f*sqrtf(gain[16+pool]),threshold=-52.f+gap;
    bool locked=t[6*Q]>0.f,fire=(!locked && cur>threshold);
    float dv=gv[j],de=future[j]*.8187307530779818f,di=future[Q+j]*.8187307530779818f;
    ds+=dv*(-52.f-cur)-de*ee-di*ii;
    float den=1.f+25.f*fabsf((cur-threshold)/7.f);
    float raw=locked?0.f:((fire?0.f:dv)+ds/(7.f*den*den));
    float dt=.05f/gain[12+pool];
    float k=1.f+ee+ii, eq=(-52.f-70.f*ii)/k, a=expf(-k*dt);
    float x=(1.f-a)/k,y=-dt*(old-eq)*a;
    loggrad[2*Q+j]+=raw*(old-eq)*a*k*dt;
    if(!locked)loggrad[3*Q+j]-=ds*gap/(14.f*den*den);
    gv[j]=raw*a;
    de=(fire?0.f:de)+raw*(y-x*eq);
    di=(fire?0.f:di)+raw*(y+x*(-70.f-eq));
    now[j]=de;now[Q+j]=di;
    loggrad[j]+=de*t[3*Q];loggrad[Q+j]+=di*t[4*Q];
    if(p>=0){
        float scale=(flags&2)?5.f:1.f;
        for(int c=0;c<4;++c){
            const float *__restrict__ z=path+(((slot*4+c)*2)*P+p)*B+col;
            partial[(c*P+p)*B+col]+=de*z[0]*(1.54f*scale/52.f)*gain[pool]+di*z[P*B]*(1.54f*scale/18.f)*gain[4+pool];
        }
    }
}

// Long rows: prefetch 64 edges across the block, then reduce in the same
// order as the short-row code. This avoids thousands of dependent reads.
extern "C" __global__ void longrows(
    int B,int reverse,int store,int slot,int frame,int P,int N,
    const int *off,const int *index,const float *weight,const int *mask,
    const int *order,const int *info,const float *gain,
    const float *input,const unsigned char *prior,float *path,
    const float *future,const float *external,const float *excess,float *scratch){
    int row=order[blockIdx.x];
    if(info[row*4]&1)return;
    int col=threadIdx.x,p=info[row*4+2],d=info[row*4+1];
    int begin=off[row],end=off[row+1];
    float x=0.f,y=0.f;
    if(reverse && col<B){
        x=excess[(frame/50*N+row)*B+col];
        if(d>=0)x+=external[(frame*25+d)*B+col];
    }
    extern __shared__ float vals[];
    for(int at=begin;at<end;at+=64){
        int len=min(64,end-at);
        for(int ix=threadIdx.x;ix<len*B;ix+=blockDim.x){
            int edge=at+ix/B,c=ix%B,k=index[edge];
            if(reverse) vals[ix]=weight[edge]*future[k*B+c];
            else {
                float a=(k<0)?input[(-k-1)*B+c]*.001f:float(prior[k*B+c]);
                int cls=mask[edge];
                float z=a*fabsf(weight[edge]);
                vals[ix]=cls?z*gain[7+cls]:z;
            }
        }
        __syncthreads();
        if(col<B){
            for(int ix=0;ix<len;ix++){
                float z=vals[ix*B+col];
                if(reverse)x+=z;
                else{
                    int m=at+ix;
                    if(store && p>=0 && mask[m])path[(((slot*4+mask[m]-1)*2+(weight[m]<0))*P+p)*B+col]+=z;
                    if(weight[m]>0)x+=z;else y+=z;
                }
            }
        }
        __syncthreads();
    }
    if(col<B){scratch[row*B+col]=x;scratch[(row+N)*B+col]=y;}
}
