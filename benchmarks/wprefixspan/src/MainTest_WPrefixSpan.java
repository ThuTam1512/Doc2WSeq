import algorithm.AlgoWPrefixSpan;
import database.ClickstreamDatabase;
import java.io.File;
import java.io.IOException;
import java.nio.file.Paths;
import java.util.Locale;
import util.AsyncPatternSink;
import util.MemorySampler;

public class MainTest_WPrefixSpan {
    private static final String T="╔══════════════════════════════════════════════════════════════╗";
    private static final String S="╠══════════════════════════════════════════════════════════════╣";
    private static final String B="╚══════════════════════════════════════════════════════════════╝";
    private static final String V="║";
    private static final int W=62;

    public static void main(String[] args) throws IOException {
        Locale.setDefault(Locale.US);
        String db=p(a(args,0,"Dataset/SIGN.txt")), wf=p(a(args,1,"Weight/SIGN.txt"));
        double mws=d(args,2,0.01);
        String out=p(a(args,3,"output/frequent_patterns.txt"));
        int thr=n(args,4,6);
        System.out.println(); System.out.println(T);
        System.out.println(r("  W-PrefixSpan  Benchmark Runner"));
        System.out.println(B);
        chk(db,"Database"); chk(wf,"Weights");
        System.out.println("[LOAD] Reading database ...");
        ClickstreamDatabase cdb=new ClickstreamDatabase(); cdb.load(db,wf);
        bench(cdb,mws,thr,out);
    }

    private static void bench(ClickstreamDatabase db, double mws, int thr, String out) throws IOException {
        System.gc();System.gc();
        try{Thread.sleep(200);}catch(InterruptedException e){Thread.currentThread().interrupt();}
        Runtime rt=Runtime.getRuntime();
        long base=rt.totalMemory()-rt.freeMemory();
        MemorySampler ms=new MemorySampler(); ms.start();
        AlgoWPrefixSpan alg=new AlgoWPrefixSpan();
        try(AsyncPatternSink sink=new AsyncPatternSink(Paths.get(out))) { alg.run(db,mws,thr,sink); }
        ms.stop();
        double peakMB=Math.max(0,ms.getPeakUsedBytes()-base)/(1024.*1024.);
        long rms=alg.getRuntimeMs(), freq=alg.getFrequentPatternCount();
        double tp=rms>0?freq*1000./rms:0;
        System.out.println(); System.out.println(T);
        System.out.println(r("  W-PrefixSpan  Results"));
        System.out.println(S);
        System.out.println(r(String.format("  Runtime                  : %,d ms",rms)));
        System.out.println(r(String.format("  Frequent patterns        : %,d",freq)));
        System.out.println(r(String.format("  Throughput               : %,.0f patterns/s",tp)));
        System.out.println(r(String.format("  Peak RAM (algorithm)     : %.2f MB",peakMB)));
        System.out.println(B); System.out.println();
    }

    static String r(String c){if(c.length()>W)c=c.substring(0,W-3)+"...";return V+c+" ".repeat(W-c.length())+V;}
    static String a(String[] a,int i,String d){return a!=null&&a.length>i&&a[i]!=null&&!a[i].trim().isEmpty()?a[i].trim():d;}
    static double d(String[] a,int i,double d){String r=a(a,i,null);if(r==null)return d;try{return Double.parseDouble(r);}catch(Exception e){return d;}}
    static int n(String[] a,int i,int d){String r=a(a,i,null);if(r==null)return d;try{return Integer.parseInt(r);}catch(Exception e){return d;}}
    static String p(String s){return new File(s).isAbsolute()?s:Paths.get(System.getProperty("user.dir")).resolve(s).normalize().toString();}
    static void chk(String p,String l){if(!new File(p).isFile()){System.err.printf("[ERROR] %s not found: %s%n",l,p);System.exit(1);}}
}
