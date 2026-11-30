// Offline reference-data generation ONLY. Online neural inference is separate.
// Correct MATPOWER pi-model, real taps and complex phase shifts; baseMVA=100.
#include <algorithm>
#include <cmath>
#include <complex>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>
#include <unordered_set>
#include <cstring>
#include "nicslu.h"
using namespace std;
using C=complex<double>;
const double PI=acos(-1.0);
struct Bus {int original,type; double pd,qd,gs,bs,vm,va,p,q;};
struct Branch {int f,t; double r,x,b,tap,shift,status;};
struct Generator {int bus; double pg,qg,qmax,qmin;};
vector<vector<double>> read_rows(string path) {
 ifstream f(path); if(!f)throw runtime_error("Missing "+path);
 vector<vector<double>> rows; string s;
 while(getline(f,s)){istringstream in(s);vector<double> r;double v;while(in>>v)r.push_back(v);if(r.empty())continue;if(r[0]==-1)break;rows.push_back(r);}return rows;
}
struct System {
 vector<Bus> buses; vector<Branch> branches;vector<Generator> generators;
 vector<map<int,C>> y;vector<int> angle,mag;int dim=0,slack=-1;
 INicsLU cached_solver=nullptr;double* cached_cfg=nullptr;const double* cached_stats=nullptr;
 vector<_uint_t> ap,ai;vector<double> ax,rhs,dx;
 void release(){if(cached_solver){cached_solver->DestroyThreads();cached_solver->Free();cached_solver=nullptr;}}
 ~System(){release();}
 System(string root,int n){
  map<int,int> ids;
  for(auto r:read_rows(root+"/IEEE_"+to_string(n)+"/bus.txt")){
   if(r.size()<13)throw runtime_error("Bad bus row");int id=buses.size();ids[(int)r[0]]=id;
   buses.push_back({(int)r[0],(int)r[1],r[2],r[3],r[4],r[5],r[7],r[8]*PI/180,-r[2]/100,-r[3]/100});
   if((int)r[1]==3){if(slack!=-1)throw runtime_error("Multiple reference buses not supported");slack=id;}
  }
  if((int)buses.size()!=n||slack<0)throw runtime_error("Bus count/reference mismatch");
  for(auto r:read_rows(root+"/IEEE_"+to_string(n)+"/gen.txt")){
   if(r.size()<5)throw runtime_error("Bad generator row");if(r.size()>=8&&r[7]==0)continue;int i=ids.at((int)r[0]);generators.push_back({i,r[1],r[2],r[3],r[4]});
   buses[i].p+=r[1]/100;if(buses[i].type==1)buses[i].q+=r[2]/100;
  }
  for(auto r:read_rows(root+"/IEEE_"+to_string(n)+"/line.txt")){
   if(r.size()<13)throw runtime_error("Bad branch row");branches.push_back({ids.at((int)r[0]),ids.at((int)r[1]),r[2],r[3],r[4],r[8],r[9],r[10]});
  }
  angle.assign(n,-1);mag.assign(n,-1);
  for(int i=0;i<n;i++)if(i!=slack)angle[i]=dim++;
  for(int i=0;i<n;i++)if(buses[i].type==1)mag[i]=dim++;
 }
 bool connected(int outage){
  vector<vector<int>> a(buses.size());for(int k=0;k<(int)branches.size();k++){auto e=branches[k];if(k==outage||!e.status)continue;a[e.f].push_back(e.t);a[e.t].push_back(e.f);}
  vector<int> seen(buses.size());queue<int> q;q.push(slack);seen[slack]=1;while(!q.empty()){int i=q.front();q.pop();for(int j:a[i])if(!seen[j]){seen[j]=1;q.push(j);}}return accumulate(seen.begin(),seen.end(),0)==(int)buses.size();
 }
 void topology(int outage){
  release();
  y.assign(buses.size(),{});for(int i=0;i<(int)buses.size();i++)y[i][i]=C(buses[i].gs,buses[i].bs)/100.;
  for(int k=0;k<(int)branches.size();k++){auto e=branches[k];if(k==outage||!e.status)continue;
   C ys=1./C(e.r,e.x),tap=polar(e.tap==0?1.:e.tap,e.shift*PI/180),ytt=ys+C(0,e.b/2);
   y[e.f][e.f]+=ytt/norm(tap);y[e.t][e.t]+=ytt;y[e.f][e.t]-=ys/conj(tap);y[e.t][e.f]-=ys/tap;
  }
 }
 vector<C> power(const vector<double>& a,const vector<double>& v){
  vector<C> u(v.size()),s(v.size());for(int i=0;i<(int)v.size();i++)u[i]=polar(v[i],a[i]);
  for(int i=0;i<(int)v.size();i++){C cur=0;for(auto [j,z]:y[i])cur+=z*u[j];s[i]=u[i]*conj(cur);}return s;
 }
 double residual(const vector<C>& s,const vector<double>& p,const vector<double>& q){double m=0;for(int i=0;i<(int)s.size();i++){if(!isfinite(s[i].real())||!isfinite(s[i].imag()))return numeric_limits<double>::infinity();if(angle[i]>=0)m=max(m,abs(p[i]-s[i].real()));if(mag[i]>=0)m=max(m,abs(q[i]-s[i].imag()));}return m;}
 enum class Outcome { other, diverged };
 Outcome outcome=Outcome::other;
 bool solve(vector<double>& a,vector<double>& v,const vector<double>& p,const vector<double>& q,bool conventional=false){
  outcome=Outcome::other; double initial=0.;
  INicsLU& solver=cached_solver;double*& cfg=cached_cfg;const double*& stats=cached_stats;
  ap.resize(dim+1);rhs.resize(dim);dx.resize(dim);auto& b=rhs;
  auto cleanup=[&](){if(solver){solver->DestroyThreads();solver->Free();solver=nullptr;}};
  for(int it=0;it<(conventional?51:60);it++){
   auto s=power(a,v);double r=residual(s,p,q);if(it==0)initial=r;
   if(!isfinite(r) || (conventional && r>1e5 && r>1e4*initial)){
    outcome=Outcome::diverged;cleanup();return false;
   }
   if(conventional && it==50 && r>1e-4)return false;
   if(r<=(conventional?1e-4:1e-10)){return true;}
   vector<map<int,double>> jac(dim);
   for(int i=0;i<(int)buses.size();i++){
    int ar=angle[i],qr=mag[i];if(ar>=0)b[ar]=p[i]-s[i].real();if(qr>=0)b[qr]=q[i]-s[i].imag();
    for(auto [j,z]:y[i]){
     double g=z.real(),bb=z.imag(),c=cos(a[i]-a[j]),sn=sin(a[i]-a[j]);
     if(i==j){
      if(ar>=0){jac[ar][ar]=-s[i].imag()-bb*v[i]*v[i];if(qr>=0)jac[ar][qr]=s[i].real()/v[i]+g*v[i];}
      if(qr>=0){jac[qr][ar]=s[i].real()-g*v[i]*v[i];jac[qr][qr]=s[i].imag()/v[i]-bb*v[i];}
     }else{
      if(ar>=0&&angle[j]>=0)jac[ar][angle[j]]=v[i]*v[j]*(g*sn-bb*c);
      if(ar>=0&&mag[j]>=0)jac[ar][mag[j]]=v[i]*(g*c+bb*sn);
      if(qr>=0&&angle[j]>=0)jac[qr][angle[j]]=-v[i]*v[j]*(g*c+bb*sn);
      if(qr>=0&&mag[j]>=0)jac[qr][mag[j]]=v[i]*(g*sn-bb*c);
     }
    }
   }
   ai.clear();ax.clear();for(int i=0;i<dim;i++){ap[i]=ai.size();for(auto [j,z]:jac[i]){ai.push_back(j);ax.push_back(z);}}ap[dim]=ai.size();
   if(!solver){int err=NicsLU_Initialize(&solver,&cfg,&stats,nullptr);if(err!=0||!solver){cerr<<"initialize="<<err<<endl;cleanup();return false;}cfg[3]=4;cfg[18]=0;
    err=solver->Analyze(dim,ax.data(),ai.data(),ap.data(),MATRIX_REAL_ROW,nullptr,nullptr,nullptr,nullptr);if(err!=0){cerr<<"analyze="<<err<<endl;cleanup();return false;}
    // One thread returns a nonnegative NICSLU warning, not an error. Avoid
    // spawning worker threads for every small offline PF reference problem.
    err=solver->CreateThreads(1);if(err<0){cerr<<"threads="<<err<<endl;cleanup();return false;}}
   int err=solver->FactorizeMatrix(ax.data(),it==0?1:0);if(err!=0){cerr<<"factor="<<err<<endl;cleanup();return false;}
   err=solver->Solve(b.data(),dx.data());if(err!=0){cerr<<"solve="<<err<<endl;cleanup();return false;}
   if(conventional){
    for(int i=0;i<(int)v.size();i++){
     if(angle[i]>=0)a[i]+=dx[angle[i]];
     if(mag[i]>=0){v[i]+=dx[mag[i]];if(v[i]<0){v[i]=-v[i];a[i]+=PI;}}
    }
    continue;
   }
   bool accepted=false;
   for(double step=1;step>=1./1024;step*=.5){auto aa=a,vv=v;bool valid=true;for(int i=0;i<(int)v.size();i++){if(angle[i]>=0)aa[i]+=step*dx[angle[i]];if(mag[i]>=0)vv[i]+=step*dx[mag[i]];if(vv[i]<.15||vv[i]>2.0)valid=false;}
    if(valid&&residual(power(aa,vv),p,q)<r){a=aa;v=vv;accepted=true;break;}}
   if(!accepted){cleanup();return false;}
  }cleanup();return false;
 }
};

// Supplementary test-only data; run independently on existing dataset roots.
void divergence_suite(int n,const string& cases,const string& root){
 System s(cases,n);s.topology(-1);
 string folder=root+"/IEEE_"+to_string(n);
 filesystem::create_directories(folder);
 string path=folder+"/nr_divergence.csv";
 if(filesystem::exists(path))throw runtime_error("Divergence suite already exists");
 const uint64_t seed=2026113000ULL+n;
 mt19937_64 rng(seed);uniform_real_distribution<double> u(-1.,1.);
 ofstream out(path+".partial");out<<setprecision(17)<<"sample,bus,p,q,a0,v0,at,vt\n";
 int count=0;
 for(int trial=0;trial<100000 && count<100;trial++){
  vector<double> a(n),v(n),p(n),q(n);
  for(int i=0;i<n;i++){
   auto b=s.buses[i];a[i]=b.va;v[i]=b.vm;
   p[i]=b.p*(1.+(b.type!=3?.1*u(rng):0.));
   q[i]=b.q*(1.+(b.type==1?.1*u(rng):0.));
  }
  if(!s.solve(a,v,p,q))continue;
  auto a0=a,v0=v;
  double amplitude=min(1.2,.25+.10*(trial/100));
  for(int i=0;i<n;i++){
   if(s.angle[i]>=0)a0[i]+=amplitude*u(rng);
   if(s.mag[i]>=0)v0[i]+=.1*u(rng);
  }
  auto an=a0,vn=v0;
  s.release(); // Screen each candidate with a fresh symbolic factorization.
  s.solve(an,vn,p,q,true);
  if(s.outcome!=System::Outcome::diverged)continue;
  for(int i=0;i<n;i++)out<<count<<','<<i<<','<<p[i]<<','<<q[i]<<','<<a0[i]<<','<<v0[i]<<','<<a[i]<<','<<v[i]<<'\n';
  count++;
 }
 out.close();if(!out || count!=100)throw runtime_error("Incomplete divergence suite");
 filesystem::rename(path+".partial",path);
}
// Version strict10_grid20_n1_200_manuscript. All labels are freshly solved using
// the selected outage Ybus and the actual sampled full-network injections.
int main(int argc,char** argv){try{
 if(argc==5 && string(argv[1])=="--divergence"){divergence_suite(stoi(argv[2]),argv[3],argv[4]);return 0;}
 if(argc<6 || argc>9)throw runtime_error("usage: DATA_Inproved n source_root output_root train_count val_count [grid_bins=20] [per_cell=10] [200]");
 int n=stoi(argv[1]),nt=stoi(argv[4]),nv=stoi(argv[5]);
 constexpr int n1count=200;
 if(argc==9 && stoi(argv[8])!=n1count)throw runtime_error("The outage suite contains exactly 200 cases per system");
 int bins=argc>6?stoi(argv[6]):20,percell=argc>7?stoi(argv[7]):10;
 if(bins<4||bins%4||percell<1||nt<1||nv<1)throw runtime_error("Invalid counts/grid");
 string out=string(argv[3])+"/IEEE_"+to_string(n);filesystem::create_directories(out);
 if(filesystem::exists(out+"/state.csv"))throw runtime_error("Refusing to overwrite existing data; use clean output directory");
 System s(argv[2],n);const uint64_t seed=2026112600ULL+n;mt19937_64 rng(seed);
 uniform_real_distribution<double> un(-1.,1.),unit(0.,1.);
 auto draw=[&](double lo,double hi){return lo+(hi-lo)*(1e-7+(1-2e-7)*unit(rng));};
 vector<pair<int,int>> inject,coords;
 for(int i=0;i<n;i++){
  if(i!=s.slack){coords.push_back({i,0});if(abs(s.buses[i].p)>1e-12)inject.push_back({i,0});}
  if(s.buses[i].type==1){coords.push_back({i,1});if(abs(s.buses[i].q)>1e-12)inject.push_back({i,1});}
 }
 if(inject.empty())throw runtime_error("No nonzero injection coordinates");
 vector<int> eligible;for(int k=0;k<(int)s.branches.size();k++)if(s.branches[k].status&&s.connected(k))eligible.push_back(k);
 if(eligible.empty()&&n1count)throw runtime_error("No connected N-1 outages");
 vector<int> planned;while((int)planned.size()<n1count){auto batch=eligible;shuffle(batch.begin(),batch.end(),rng);for(int k:batch){if((int)planned.size()==n1count)break;planned.push_back(k);}}
 vector<int> tid_for_branch(s.branches.size(),-1),outages{-1};
 for(int k:planned)if(tid_for_branch[k]<0){tid_for_branch[k]=outages.size();outages.push_back(k);}
 vector<int> n1region(n1count);for(int i=n1count/2;i<n1count;i++)n1region[i]=1;shuffle(n1region.begin(),n1region.end(),rng);
 ofstream buses(out+"/bus.csv"),branches(out+"/branch.csv"),gens(out+"/generator.csv"),topos(out+"/topology.csv"),ys(out+"/ybus.csv"),meta(out+"/meta.csv"),state(out+"/state.csv"),audit(out+"/generation.csv");
 for(auto* f:{&buses,&branches,&gens,&topos,&ys,&meta,&state,&audit})*f<<setprecision(17);
 buses<<"bus,type,p0,q0,vm0,va0,gs,bs,original_id\n";
 for(int i=0;i<n;i++){auto b=s.buses[i];buses<<i<<','<<b.type<<','<<b.p<<','<<b.q<<','<<b.vm<<','<<b.va<<','<<b.gs<<','<<b.bs<<','<<b.original<<'\n';}
 branches<<"branch,f,t,r,x,b,tap,shift,status\n";
 for(int k=0;k<(int)s.branches.size();k++){auto e=s.branches[k];branches<<k<<','<<e.f<<','<<e.t<<','<<e.r<<','<<e.x<<','<<e.b<<','<<e.tap<<','<<e.shift<<','<<e.status<<'\n';}
 gens<<"bus,pg,qg,qmax,qmin\n";for(auto g:s.generators)gens<<g.bus<<','<<g.pg<<','<<g.qg<<','<<g.qmax<<','<<g.qmin<<'\n';
 topos<<"topology,outage,partition\n";ys<<"topology,i,j,g,b\n";
 for(int tid=0;tid<(int)outages.size();tid++){
  s.topology(outages[tid]);topos<<tid<<','<<outages[tid]<<','<<(tid==0?"base":"test")<<'\n';
  for(int i=0;i<n;i++)for(auto [j,w]:s.y[i])ys<<tid<<','<<i<<','<<j<<','<<w.real()<<','<<w.imag()<<'\n';
 }
 meta<<"sample,topology,operating_point,split,region,initialization,reference_residual,test_suite,outage,d_infty,pq_signed,x_signed,x_low,x_high,pq_low,pq_high,grid_x,grid_pq,problem_hash\n";
 state<<"sample,bus,p,q,a0,v0,at,vt\n";
 audit<<"topology,split,test_suite,region,grid_x,grid_pq,requested,accepted,reference_failed,region_rejected,duplicate_rejected,attempts\n";
 vector<double> ba(n),bv(n),bp(n),bq(n);for(int i=0;i<n;i++){auto b=s.buses[i];ba[i]=b.va;bv[i]=b.vm;bp[i]=b.p;bq[i]=b.q;}
 s.topology(-1);if(!s.solve(ba,bv,bp,bq))throw runtime_error("Base reference failed");
 int current_tid=0,sample=0,op=0;unordered_set<uint64_t> unique;
 auto hash_problem=[&](int tid,const vector<double>& p,const vector<double>& q){
  uint64_t h=1469598103934665603ULL;auto add=[&](uint64_t x){for(int j=0;j<8;j++){h^=(x>>(8*j))&255;h*=1099511628211ULL;}};add(tid);
  for(auto [i,c]:inject){uint64_t bits;double value=c?q[i]:p[i];memcpy(&bits,&value,8);add(bits);}return h;
 };
 auto generate=[&](int tid,string split,string suite,bool want_ood,int wanted,int gx,int gp,int init_offset){
  if(tid!=current_tid){s.topology(outages[tid]);current_tid=tid;}
  int accepted=0,attempts=0,failed=0,rejected=0,duplicates=0;
  double xl=gx<0?0.:-2.+4.*gx/bins,xh=gx<0?0.:-2.+4.*(gx+1)/bins;
  double pl=gp<0?0.:-2.+4.*gp/bins,ph=gp<0?0.:-2.+4.*(gp+1)/bins;
  while(accepted<wanted&&attempts<(suite=="n1"?50:max(5000,wanted*50))){
   attempts++;int operating=op++;auto p=bp,q=bq,a=ba,v=bv;
   double target_pq=gp<0?0.:draw(pl,ph);
   double amp=gp<0?(want_ood?.2:.1):.05*abs(target_pq);
   for(auto [i,c]:inject){double delta=amp*un(rng)*(c?abs(bq[i]):abs(bp[i]));if(c)q[i]+=delta;else p[i]+=delta;}
   if(gp>=0){auto [i,c]=inject[rng()%inject.size()];if(c)q[i]=bq[i]+.1*target_pq*abs(bq[i]);else p[i]=bp[i]+.1*target_pq*abs(bp[i]);}
   double dinf=0.,signed_pq=0.;for(auto [i,c]:inject){double dr=c?(q[i]-bq[i])/abs(bq[i]):(p[i]-bp[i])/abs(bp[i]);if(abs(dr)>dinf){dinf=abs(dr);signed_pq=dr/.1;}}
   bool actual_ood=dinf>.1;
   if(dinf>.2+1e-12||actual_ood!=want_ood){rejected++;continue;}
   uint64_t fingerprint=hash_problem(tid,p,q);if(unique.count(fingerprint)){duplicates++;continue;}
   // Recompute the label for THIS (topology, P, Q); never reuse a prior label.
   if(!s.solve(a,v,p,q)){failed++;continue;}
   auto a0=ba,v0=bv;string init;double signed_x=0.;
   if(gx>=0){
    init="grid_reference_perturbation";a0=a;v0=v;double target_x=draw(xl,xh);
    for(auto [i,c]:coords){double delta=.05*abs(target_x)*un(rng);if(c)v0[i]+=delta;else a0[i]+=delta;}
    auto [i,c]=coords[rng()%coords.size()];if(c)v0[i]=v[i]+.1*target_x;else a0[i]=a[i]+.1*target_x;
   }else{
    int mode=(init_offset+accepted)%3;
    if(mode==0)init="case_start";
    else if(mode==1){init="flat";for(int i=0;i<n;i++){a0[i]=ba[s.slack];if(s.buses[i].type==1)v0[i]=1.;}}
    else{init="perturbed_reference";a0=a;v0=v;double ea=pow(10.,-6+5*unit(rng)),ev=pow(10.,-6+5*unit(rng));for(auto [i,c]:coords){if(c)v0[i]+=ev*un(rng);else a0[i]+=ea*un(rng);}}
   }
   bool valid=true;for(double vv:v0)if(!isfinite(vv)||vv<=.15||vv>=2.)valid=false;
   if(!valid){rejected++;continue;}
   for(auto [i,c]:coords){double dx=(c?v0[i]-v[i]:a0[i]-a[i])/.1;if(abs(dx)>abs(signed_x))signed_x=dx;}
   if(gx>=0&&(signed_x<xl||signed_x>xh||signed_pq<pl||signed_pq>ph))throw runtime_error("Grid placement error");
   double residual=s.residual(s.power(a,v),p,q);if(!isfinite(residual)||residual>1e-10)throw runtime_error("Bad label residual");
   unique.insert(fingerprint);
   meta<<sample<<','<<tid<<','<<operating<<','<<split<<','<<(actual_ood?"OOD":"ID")<<','<<init<<','<<residual<<','<<suite<<','<<outages[tid]<<','<<dinf<<','<<signed_pq<<','<<signed_x<<','<<xl<<','<<xh<<','<<pl<<','<<ph<<','<<gx<<','<<gp<<','<<fingerprint<<'\n';
   for(int i=0;i<n;i++)state<<sample<<','<<i<<','<<p[i]<<','<<q[i]<<','<<a0[i]<<','<<v0[i]<<','<<a[i]<<','<<v[i]<<'\n';
   sample++;accepted++;
  }
  audit<<tid<<','<<split<<','<<suite<<','<<(want_ood?"OOD":"ID")<<','<<gx<<','<<gp<<','<<wanted<<','<<accepted<<','<<failed<<','<<rejected<<','<<duplicates<<','<<attempts<<'\n';
  state.flush();meta.flush();audit.flush();
  if(!state||!meta||!audit)throw runtime_error("Output write failed");
  if(accepted!=wanted&&suite!="n1")throw runtime_error("Reference generation incomplete; see generation.csv");
  if(gx<0||gp==bins-1)cout<<"system="<<n<<" suite="<<suite<<" split="<<split<<" topology="<<tid<<" completed="<<sample<<" failures="<<failed<<endl;
  return accepted==wanted;
 };
 generate(0,"train","base",false,nt,-1,-1,0);
 generate(0,"val","base",false,nv,-1,-1,0);
 for(int gx=0;gx<bins;gx++)for(int gp=0;gp<bins;gp++){
  double mid=-2.+4.*(gp+.5)/bins;generate(0,"test","grid",abs(mid)>1.,percell,gx,gp,0);
 }
 unordered_set<int> failed_outages,used_outages;
 for(int k=0;k<n1count;k++){
  int branch=planned[k];
  for(int retry=0;;retry++){
   if(retry>(int)eligible.size())throw runtime_error("Insufficient solvable connected N-1 scenarios");
   if(failed_outages.count(branch)||retry||(eligible.size()>=size_t(n1count)&&used_outages.count(branch))){
    vector<int> candidates;for(int e:eligible)if(!failed_outages.count(e)&&!used_outages.count(e))candidates.push_back(e);
    if(candidates.empty())for(int e:eligible)if(!failed_outages.count(e))candidates.push_back(e);
    if(candidates.empty())throw runtime_error("No remaining connected N-1 candidates");
    branch=candidates[rng()%candidates.size()];
   }
   if(tid_for_branch[branch]<0){
    int tid=outages.size();tid_for_branch[branch]=tid;outages.push_back(branch);
    s.topology(branch);current_tid=tid;topos<<tid<<','<<branch<<",test\n";
    for(int i=0;i<n;i++)for(auto [j,w]:s.y[i])ys<<tid<<','<<i<<','<<j<<','<<w.real()<<','<<w.imag()<<'\n';
   }
   if(generate(tid_for_branch[branch],"test","n1",n1region[k],1,-1,-1,k)){used_outages.insert(branch);break;}
   failed_outages.insert(branch);
   cerr<<"N-1 reference retries exhausted; resampling branch="<<branch<<endl;
  }
 }
 ofstream done(out+"/COMPLETE.json");
 done<<"{\"version\":\"strict10_grid20_n1_200_manuscript\",\"system\":"<<n<<",\"samples\":"<<sample<<",\"train\":"<<nt<<",\"val\":"<<nv<<",\"base_test\":"<<bins*bins*percell<<",\"n1_test\":"<<n1count<<",\"outages\":"<<outages.size()-1<<",\"eligible_outages\":"<<eligible.size()<<",\"seed\":"<<seed<<",\"baseMVA\":100,\"q_limits_enforced\":false,\"reference_tolerance\":1e-10,\"id_max\":0.1,\"ood_max\":0.2,\"grid_bins\":"<<bins<<",\"grid_per_cell\":"<<percell<<",\"x_scale_angle_rad\":0.1,\"x_scale_voltage_pu\":0.1}";
 return 0;
}catch(const exception& e){cerr<<e.what()<<endl;return 1;}}
