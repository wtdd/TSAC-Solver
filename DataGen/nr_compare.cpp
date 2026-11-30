#define main dataset_main
#include "DATA_Inproved.cpp"
#undef main
#include <chrono>
int main(int argc,char** argv){
 if(argc!=4)return 2;
 int n=stoi(argv[1]); System system(argv[2],n);
 ifstream meta(argv[3]); string line;
 getline(meta,line);
 cout<<"sample,suite,residual,seconds\n"<<setprecision(17);
 int previous=-999;
 while(getline(meta,line)){
  istringstream stream(line);vector<string> fields;string field;
  while(getline(stream,field,','))fields.push_back(field);
  if(fields.at(3)!="test")continue;
  int sample=stoi(fields[0]),outage=stoi(fields[8]);
  if(outage!=previous){system.topology(outage);previous=outage;}
  vector<double> p(n),q(n),a(n),v(n),ar(n),vr(n);
  for(int i=0;i<n;i++){
   if(!getline(cin,line))throw runtime_error("Missing state");
   replace(line.begin(),line.end(),',',' ');istringstream row(line);
   int id,bus;
   if(!(row>>id>>bus>>p[i]>>q[i]>>a[i]>>v[i]>>ar[i]>>vr[i]) || id!=sample || bus!=i)
    throw runtime_error("State alignment");
  }
  if(system.residual(system.power(ar,vr),p,q)>1e-9)throw runtime_error("Reference mismatch");
  if(fields[7]=="divergence")system.release();
  auto start=chrono::steady_clock::now();
  system.solve(a,v,p,q,true);
  double seconds=chrono::duration<double>(chrono::steady_clock::now()-start).count();
  cout<<sample<<','<<fields[7]<<','<<system.residual(system.power(a,v),p,q)<<','<<seconds<<'\n';
 }
}
