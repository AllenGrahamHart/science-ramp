// Exact separation of the market inequality. A label lives at *return*
// from a run (after the travel shock) and already uses the next traffic state.
#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

using namespace std;
constexpr int L = 14*18+1;
constexpr double mass[] = {.5,.5};
constexpr double trans[][2] = {{.88,.12},{.12,.88}};

struct Run {
    int start, ready, load, extra[3];
    double p[2][3], credit;
};

struct Label {
    double surplus;
    // Joint expectations E[1(next state=s) (return lateness-k)+].
    double g[2][L];
};

struct Candidate {
    const Label *from;
    int slack;
    double surplus;
};

Label extend(Candidate a, const Run &r, int end) {
    Label h{};
    h.surplus = a.surplus;
    for (int s=0; s<2; ++s) {
        // The incoming excess at slack+k gives the departure excess
        // at k. Extend to negative k using nonnegative departure delay.
        double dep[L]={};
        if (a.from) {
            for (int k=0; k<=end-18; ++k)
                if (a.slack+k<=end-18) dep[k]=a.from->g[s][a.slack+k];
        }
        double ret[L]={};
        for (int z=0; z<3; ++z) {
            const int u=r.extra[z];
            for (int k=0; k<u; ++k)
                ret[k]+=r.p[s][z]*(dep[0]+mass[s]*(u-k));
            for (int k=u; k<=end; ++k)
                ret[k]+=r.p[s][z]*dep[k-u];
        }
        for (int j=0; j<2; ++j)
            for (int k=0; k<=end; ++k)
                h.g[j][k]+=trans[s][j]*ret[k];
    }
    return h;
}

// For any fixed remaining itinerary and realization of future shocks,
// each later delay is constant + (return lateness - threshold)+.
// The thresholds are nonnegative integers. The same continuation can
// therefore cost at most W times the sum of the two maximum increases
// in joint expectations extra, conditional independence given next state
// allowing the future thresholds to be averaged independently of the past.
bool covers(const Label &a, const Label &b, int first, int end, double W) {
    double budget=(a.surplus-b.surplus)/W;
    double x=0, y=0;
    for (int k=first; k<end; ++k) {
        x=max(x,a.g[0][k]-b.g[0][k]);
        y=max(y,a.g[1][k]-b.g[1][k]);
        if (x+y>budget) return false;
    }
    return true;
}

int main() {
    int m,n;
    cin >> m >> n;
    vector<Run> jobs(n*m);
    vector<double> W(m+1);
    for (int i=0; i<n*m; ++i) {
        Run &r=jobs[i];
        cin >> r.start >> r.ready >> r.load;
        r.ready+=r.start;
        for (auto &u:r.extra) cin >> u;
        for (auto &row:r.p) for (auto &p:row) { cin >> p; p/=100; }
        cin >> r.credit;
        W[i/n]=max(W[i/n],1.01*r.load);
    }
    if (!cin || m*18>=L) return 1;
    for (int i=m-1; i>=0; --i) W[i]+=W[i+1];

    vector<vector<Label>> prior(n);
    double worst=-numeric_limits<double>::infinity();
    for (int t=0; t<m; ++t) {
        vector<vector<Label>> next(n);
        for (int j=0; j<n; ++j) {
            auto &r=jobs[t*n+j];
            vector<Candidate> pool;
            if (!t) pool.push_back({nullptr,0,r.credit});
            else for (int i=0; i<n; ++i) {
                int gap=r.start-jobs[(t-1)*n+i].ready;
                if (gap<0) continue;
                for (const auto &old:prior[i]) {
                    double wait=old.g[0][gap]+old.g[1][gap];
                    double profit=old.surplus+r.credit-1.01*r.load*wait;
                    if (t+1==m) worst=max(worst,profit);
                    else pool.push_back({&old,gap,profit});
                }
            }
            if (t+1==m) continue;
            int first=L;
            for (int k=0; k<n; ++k) {
                int gap=jobs[(t+1)*n+k].start-r.ready;
                if (gap>=0) first=min(first,gap);
            }
            sort(pool.begin(),pool.end(),[](auto a, auto b){return a.surplus>b.surplus;});
            for (auto candidate:pool) {
                Label h=extend(candidate,r,18*(t+1));
                bool useful=true;
                for (const auto &other:next[j]) {
                    if (covers(other,h,first,18*(t+1),W[t+1])) {
                        useful=false;
                        break;
                    }
                }
                if (useful) next[j].push_back(h);
            }
        }
        prior.swap(next);
    }
    cout << setprecision(17) << worst << endl;
}
