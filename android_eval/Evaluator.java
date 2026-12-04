package com.example.demo_xe;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Locale;
import java.util.Random;

/**
 * Tính các chỉ số đánh giá model nhận dạng – thuần Java (kiểm thử được ngoài Android).
 *
 *  - Precision / Recall / F1 tại ngưỡng tin cậy chọn trước (ghép cặp tham lam, IoU >= 0.5, cùng lớp)
 *  - AP từng lớp + mAP@0.5 và mAP@0.5:0.95 (nội suy 101 điểm giống Ultralytics/COCO)
 *  - Độ trùng khớp giữa 2 model (khi không có nhãn)
 *  - Bootstrap theo ảnh (ghép cặp giữa các model): khoảng tin cậy 95% cho mAP và cho CHÊNH LỆCH
 *    của từng model so với model gốc -> biết chênh lệch có ý nghĩa thống kê hay chỉ là ngẫu nhiên.
 */
public final class Evaluator {

    /** Ngưỡng tin cậy tối thiểu khi lưu kết quả để tính mAP. */
    public static final float MIN_CONF = 0.01f;
    /**
     * Ngưỡng IoU của NMS khi đánh giá – DÙNG CHUNG cho mọi model và giống hệt lúc chạy camera thực tế
     * (Detector.DEFAULT_IOU = 0.5). Giữ nguyên như các lần đo trước để số liệu cũ vẫn so sánh được.
     */
    public static final float EVAL_NMS_IOU = 0.5f;
    public static final float MATCH_IOU = 0.5f;
    /** Số lần lấy mẫu lại (bootstrap) khi tính khoảng tin cậy. */
    public static final int BOOT_N = 1000;

    private Evaluator() {}

    /** 1 ảnh: nhãn thật (null nếu không có file nhãn) + kết quả từng model + thời gian từng model. */
    public static class Sample {
        public final String name;
        public final List<BoundingBox> gt;
        public final List<List<BoundingBox>> dets = new ArrayList<>();
        /** times[m] = {pre, infer, post} ms */
        public final List<float[]> times = new ArrayList<>();

        public Sample(String name, List<BoundingBox> gt) {
            this.name = name;
            this.gt = gt;
        }
    }

    // ------------------------------------------------------------- nhãn YOLO

    /**
     * Đọc file nhãn YOLO: mỗi dòng "cls cx cy w h" (chuẩn hoá 0..1).
     * Dòng dạng polygon (segmentation: cls x1 y1 x2 y2 ...) được quy đổi thành hộp bao.
     */
    public static List<BoundingBox> parseYoloLabels(String text, List<String> labels) {
        List<BoundingBox> out = new ArrayList<>();
        if (text == null) return out;
        for (String line : text.split("\\r?\\n")) {
            line = line.trim();
            if (line.isEmpty() || line.startsWith("#")) continue;
            String[] t = line.split("[\\s,]+");
            if (t.length < 5) continue;
            try {
                int cls = (int) Float.parseFloat(t[0]);
                float x1, y1, x2, y2;
                if (t.length == 5 || t.length == 6) {
                    float cx = Float.parseFloat(t[1]), cy = Float.parseFloat(t[2]);
                    float w = Float.parseFloat(t[3]), h = Float.parseFloat(t[4]);
                    x1 = cx - w / 2; y1 = cy - h / 2; x2 = cx + w / 2; y2 = cy + h / 2;
                } else {
                    x1 = y1 = Float.MAX_VALUE; x2 = y2 = -Float.MAX_VALUE;
                    for (int k = 1; k + 1 < t.length; k += 2) {
                        float x = Float.parseFloat(t[k]), y = Float.parseFloat(t[k + 1]);
                        x1 = Math.min(x1, x); x2 = Math.max(x2, x);
                        y1 = Math.min(y1, y); y2 = Math.max(y2, y);
                    }
                }
                x1 = clamp(x1); y1 = clamp(y1); x2 = clamp(x2); y2 = clamp(y2);
                if (x2 <= x1 || y2 <= y1) continue;
                String name = labels != null && cls >= 0 && cls < labels.size() ? labels.get(cls) : "class_" + cls;
                out.add(new BoundingBox(x1, y1, x2, y2, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1, 1f, cls, name));
            } catch (NumberFormatException ignored) {
            }
        }
        return out;
    }

    private static float clamp(float v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }

    public static List<BoundingBox> filter(List<BoundingBox> dets, float conf) {
        List<BoundingBox> out = new ArrayList<>();
        if (dets == null) return out;
        for (BoundingBox b : dets) if (b.cnf >= conf) out.add(b);
        return out;
    }

    private static List<BoundingBox> sortedDesc(List<BoundingBox> dets) {
        List<BoundingBox> s = new ArrayList<>(dets);
        Collections.sort(s, (a, b) -> Float.compare(b.cnf, a.cnf));
        return s;
    }

    /** Ghép cặp tham lam: trả về mảng TP (true/false) cho danh sách dets ĐÃ sắp xếp giảm dần. */
    static boolean[] greedyMatch(List<BoundingBox> detsSorted, List<BoundingBox> gt, float iouThr) {
        boolean[] tp = new boolean[detsSorted.size()];
        boolean[] used = new boolean[gt.size()];
        for (int i = 0; i < detsSorted.size(); i++) {
            BoundingBox d = detsSorted.get(i);
            int best = -1;
            float bestIou = iouThr;
            for (int j = 0; j < gt.size(); j++) {
                if (used[j] || gt.get(j).cls != d.cls) continue;
                float iou = YoloDecoder.iou(d, gt.get(j));
                if (iou >= bestIou) { bestIou = iou; best = j; }
            }
            if (best >= 0) { used[best] = true; tp[i] = true; }
        }
        return tp;
    }

    // ------------------------------------------------------------- P / R / F1

    public static class Prf {
        public int tp, fp, fn;
        public double precision() { return tp + fp == 0 ? 0 : tp / (double) (tp + fp); }
        public double recall() { return tp + fn == 0 ? 0 : tp / (double) (tp + fn); }
        public double f1() {
            double p = precision(), r = recall();
            return p + r == 0 ? 0 : 2 * p * r / (p + r);
        }
    }

    public static Prf prf(List<Sample> samples, int model, float conf, float iouThr) {
        Prf r = new Prf();
        for (Sample s : samples) {
            if (s.gt == null) continue;
            List<BoundingBox> d = sortedDesc(filter(s.dets.get(model), conf));
            boolean[] tp = greedyMatch(d, s.gt, iouThr);
            int t = 0;
            for (boolean b : tp) if (b) t++;
            r.tp += t;
            r.fp += d.size() - t;
            r.fn += s.gt.size() - t;
        }
        return r;
    }

    // ------------------------------------------------------------- AP / mAP

    public static int countLabeled(List<Sample> samples) {
        int n = 0;
        for (Sample s : samples) if (s.gt != null) n++;
        return n;
    }

    public static int[] gtCountPerClass(List<Sample> samples, int nc) {
        int[] n = new int[nc];
        for (Sample s : samples) {
            if (s.gt == null) continue;
            for (BoundingBox g : s.gt) if (g.cls >= 0 && g.cls < nc) n[g.cls]++;
        }
        return n;
    }

    /** AP từng lớp tại 1 ngưỡng IoU. Lớp không có nhãn thật -> NaN. */
    public static double[] apPerClass(List<Sample> samples, int model, int nc, float iouThr) {
        List<float[]> recs = new ArrayList<>(); // {conf, tp, cls}
        int[] nGt = gtCountPerClass(samples, nc);
        for (Sample s : samples) {
            if (s.gt == null) continue;
            List<BoundingBox> d = sortedDesc(filter(s.dets.get(model), MIN_CONF));
            boolean[] tp = greedyMatch(d, s.gt, iouThr);
            for (int i = 0; i < d.size(); i++) recs.add(new float[]{d.get(i).cnf, tp[i] ? 1 : 0, d.get(i).cls});
        }
        Collections.sort(recs, (a, b) -> Float.compare(b[0], a[0]));

        double[] ap = new double[nc];
        Arrays.fill(ap, Double.NaN);
        for (int c = 0; c < nc; c++) {
            if (nGt[c] == 0) continue;
            List<Double> rec = new ArrayList<>(), pre = new ArrayList<>();
            int ctp = 0, cfp = 0;
            for (float[] r : recs) {
                if ((int) r[2] != c) continue;
                if (r[1] > 0) ctp++; else cfp++;
                rec.add(ctp / (double) nGt[c]);
                pre.add(ctp / (double) (ctp + cfp));
            }
            ap[c] = computeAp(rec, pre);
        }
        return ap;
    }

    /** Giống ultralytics.utils.metrics.compute_ap (method="interp", 101 điểm). */
    static double computeAp(List<Double> recall, List<Double> precision) {
        int n = recall.size();
        double[] r = new double[n], p = new double[n];
        for (int i = 0; i < n; i++) { r[i] = recall.get(i); p[i] = precision.get(i); }
        return computeAp(r, p, n);
    }

    static double computeAp(double[] recall, double[] precision, int n) {
        double[] mrec = new double[n + 2], mpre = new double[n + 2];
        mrec[0] = 0; mpre[0] = 1;
        for (int i = 0; i < n; i++) { mrec[i + 1] = recall[i]; mpre[i + 1] = precision[i]; }
        mrec[n + 1] = 1; mpre[n + 1] = 0;
        for (int i = n; i >= 0; i--) mpre[i] = Math.max(mpre[i], mpre[i + 1]); // bao trên
        int pts = 101;
        double[] xs = new double[pts], ys = new double[pts];
        for (int k = 0; k < pts; k++) {
            xs[k] = k / 100.0;
            ys[k] = interp(xs[k], mrec, mpre);
        }
        double area = 0;
        for (int k = 1; k < pts; k++) area += (xs[k] - xs[k - 1]) * (ys[k] + ys[k - 1]) / 2;
        return area;
    }

    /** Giống numpy.interp với xp không giảm. */
    static double interp(double x, double[] xp, double[] fp) {
        int n = xp.length;
        if (x < xp[0]) return fp[0];
        if (x >= xp[n - 1]) return fp[n - 1];
        int lo = 0, hi = n; // tìm j = (số phần tử xp <= x) - 1
        while (lo < hi) {
            int mid = (lo + hi) >>> 1;
            if (xp[mid] <= x) lo = mid + 1; else hi = mid;
        }
        int j = lo - 1;
        if (j >= n - 1) return fp[n - 1];
        double slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
        return fp[j] + slope * (x - xp[j]);
    }

    public static double nanMean(double[] a) {
        double s = 0;
        int n = 0;
        for (double v : a) if (!Double.isNaN(v)) { s += v; n++; }
        return n == 0 ? Double.NaN : s / n;
    }

    public static double map50(List<Sample> samples, int model, int nc) {
        return nanMean(apPerClass(samples, model, nc, 0.5f));
    }

    public static double map5095(List<Sample> samples, int model, int nc) {
        double sum = 0;
        int n = 0;
        for (int k = 0; k < 10; k++) {
            double m = nanMean(apPerClass(samples, model, nc, 0.5f + 0.05f * k));
            if (!Double.isNaN(m)) { sum += m; n++; }
        }
        return n == 0 ? Double.NaN : sum / n;
    }

    // ------------------------------------------------------------- so khớp 2 model

    /** Tỉ lệ đối tượng trùng nhau (cùng lớp, IoU>=0.5) giữa model a và b: 2*khớp / (nA + nB). */
    public static double agreement(List<Sample> samples, int a, int b, float conf) {
        int matched = 0, na = 0, nb = 0;
        for (Sample s : samples) {
            List<BoundingBox> da = sortedDesc(filter(s.dets.get(a), conf));
            List<BoundingBox> db = filter(s.dets.get(b), conf);
            boolean[] tp = greedyMatch(da, db, MATCH_IOU);
            for (boolean t : tp) if (t) matched++;
            na += da.size();
            nb += db.size();
        }
        return na + nb == 0 ? 1.0 : 2.0 * matched / (na + nb);
    }

    // ------------------------------------------------------------- thống kê thời gian

    /** @return {pre, infer, post, total, minInfer, maxInfer, medianInfer, medianTotal} (ms) của model m */
    public static double[] timing(List<Sample> samples, int m) {
        double pre = 0, inf = 0, post = 0, mn = Double.MAX_VALUE, mx = 0;
        List<Double> infs = new ArrayList<>(), tots = new ArrayList<>();
        int n = 0;
        for (Sample s : samples) {
            if (m >= s.times.size() || s.times.get(m) == null) continue;
            float[] t = s.times.get(m);
            pre += t[0]; inf += t[1]; post += t[2];
            mn = Math.min(mn, t[1]); mx = Math.max(mx, t[1]);
            infs.add((double) t[1]); tots.add((double) (t[0] + t[1] + t[2]));
            n++;
        }
        if (n == 0) return new double[]{0, 0, 0, 0, 0, 0, 0, 0};
        return new double[]{pre / n, inf / n, post / n, (pre + inf + post) / n, mn, mx, median(infs), median(tots)};
    }

    public static double median(List<Double> v) {
        if (v.isEmpty()) return 0;
        List<Double> s = new ArrayList<>(v);
        Collections.sort(s);
        int k = s.size();
        return k % 2 == 1 ? s.get(k / 2) : (s.get(k / 2 - 1) + s.get(k / 2)) / 2;
    }

    // ------------------------------------------------------------- bootstrap (khoảng tin cậy)

    /** Dữ liệu đã chuẩn bị sẵn để bootstrap nhanh: kết quả ghép cặp TP/FP từng ảnh, từng ngưỡng IoU, từng lớp. */
    public static class Prepared {
        final int M, T, nc, S;
        final int[][] gtPerImage;          // [S][nc]
        final int[][][][] img;             // [M][T][nc][k] chỉ số ảnh của từng dự đoán (đã sắp theo conf giảm dần)
        final boolean[][][][] tp;          // [M][T][nc][k]

        Prepared(int M, int T, int nc, int S) {
            this.M = M; this.T = T; this.nc = nc; this.S = S;
            gtPerImage = new int[S][nc];
            img = new int[M][T][nc][];
            tp = new boolean[M][T][nc][];
        }
    }

    public static Prepared prepare(List<Sample> samples, int M, int nc) {
        List<Sample> lab = new ArrayList<>();
        for (Sample s : samples) if (s.gt != null) lab.add(s);
        int T = 10, S = lab.size();
        Prepared p = new Prepared(M, T, nc, S);
        for (int i = 0; i < S; i++)
            for (BoundingBox g : lab.get(i).gt) if (g.cls >= 0 && g.cls < nc) p.gtPerImage[i][g.cls]++;
        for (int m = 0; m < M; m++) {
            List<List<BoundingBox>> sorted = new ArrayList<>();
            for (Sample s : lab) sorted.add(sortedDesc(filter(s.dets.get(m), MIN_CONF)));
            for (int t = 0; t < T; t++) {
                float thr = 0.5f + 0.05f * t;
                List<float[]> recs = new ArrayList<>(); // {conf, tp, cls, img}
                for (int i = 0; i < S; i++) {
                    List<BoundingBox> d = sorted.get(i);
                    boolean[] tpi = greedyMatch(d, lab.get(i).gt, thr);
                    for (int k = 0; k < d.size(); k++)
                        recs.add(new float[]{d.get(k).cnf, tpi[k] ? 1 : 0, d.get(k).cls, i});
                }
                Collections.sort(recs, (a, b) -> Float.compare(b[0], a[0]));
                for (int c = 0; c < nc; c++) {
                    int cnt = 0;
                    for (float[] r : recs) if ((int) r[2] == c) cnt++;
                    int[] im = new int[cnt];
                    boolean[] tt = new boolean[cnt];
                    int k = 0;
                    for (float[] r : recs) if ((int) r[2] == c) { im[k] = (int) r[3]; tt[k] = r[1] > 0; k++; }
                    p.img[m][t][c] = im;
                    p.tp[m][t][c] = tt;
                }
            }
        }
        return p;
    }

    /** mAP@0.5 (t=0) hoặc mAP@0.5:0.95 (trung bình 10 ngưỡng) với trọng số ảnh w (số lần ảnh được bốc). */
    static double weightedMap(Prepared p, int m, int[] w, boolean all, double[] recBuf, double[] preBuf) {
        double[] nGt = new double[p.nc];
        for (int i = 0; i < p.S; i++) if (w[i] > 0) for (int c = 0; c < p.nc; c++) nGt[c] += w[i] * p.gtPerImage[i][c];
        int tEnd = all ? p.T : 1;
        double sum = 0;
        int nT = 0;
        for (int t = 0; t < tEnd; t++) {
            double s = 0;
            int n = 0;
            for (int c = 0; c < p.nc; c++) {
                if (nGt[c] <= 0) continue;
                int[] im = p.img[m][t][c];
                boolean[] tt = p.tp[m][t][c];
                double ctp = 0, cfp = 0;
                int k = 0;
                for (int r = 0; r < im.length; r++) {
                    int wi = w[im[r]];
                    if (wi == 0) continue;
                    if (tt[r]) ctp += wi; else cfp += wi;
                    recBuf[k] = ctp / nGt[c];
                    preBuf[k] = ctp / (ctp + cfp);
                    k++;
                }
                s += computeAp(recBuf, preBuf, k);
                n++;
            }
            if (n > 0) { sum += s / n; nT++; }
        }
        return nT == 0 ? Double.NaN : sum / nT;
    }

    /** Kết quả bootstrap. Chỉ số [m][0]=cận dưới 2.5%, [m][1]=cận trên 97.5%. */
    public static class Boot {
        public int B;
        public int base;
        public double[][] ci50, ci95;         // khoảng tin cậy của chính mAP từng model
        public double[][] d50, d95;           // chênh lệch so với model gốc: {ước lượng, cận dưới, cận trên}
        public double[] p50, p95;             // p-value 2 phía (bootstrap dịch tâm)
    }

    public static Boot bootstrap(Prepared p, int base, int B, long seed) {
        Boot r = new Boot();
        r.B = B; r.base = base;
        int M = p.M;
        int maxLen = 1;
        for (int m = 0; m < M; m++) for (int t = 0; t < p.T; t++) for (int c = 0; c < p.nc; c++)
            maxLen = Math.max(maxLen, p.img[m][t][c].length);
        double[] recBuf = new double[maxLen], preBuf = new double[maxLen];
        double[][] v50 = new double[M][B], v95 = new double[M][B];
        Random rnd = new Random(seed);
        int[] w = new int[p.S];
        for (int b = 0; b < B; b++) {
            Arrays.fill(w, 0);
            for (int i = 0; i < p.S; i++) w[rnd.nextInt(p.S)]++;   // cùng 1 mẫu ảnh cho MỌI model (ghép cặp)
            for (int m = 0; m < M; m++) {
                v50[m][b] = weightedMap(p, m, w, false, recBuf, preBuf);
                v95[m][b] = weightedMap(p, m, w, true, recBuf, preBuf);
            }
        }
        // Ước lượng điểm trên toàn bộ ảnh (trọng số 1)
        Arrays.fill(w, 1);
        double[] e50 = new double[M], e95 = new double[M];
        for (int m = 0; m < M; m++) {
            e50[m] = weightedMap(p, m, w, false, recBuf, preBuf);
            e95[m] = weightedMap(p, m, w, true, recBuf, preBuf);
        }
        // Khoảng tin cậy "basic bootstrap" [2θ − q97.5, 2θ − q2.5]: tự hiệu chỉnh độ lệch của bootstrap với mAP
        r.ci50 = new double[M][]; r.ci95 = new double[M][];
        r.d50 = new double[M][]; r.d95 = new double[M][];
        r.p50 = new double[M]; r.p95 = new double[M];
        for (int m = 0; m < M; m++) {
            r.ci50[m] = basicCi(e50[m], v50[m]);
            r.ci95[m] = basicCi(e95[m], v95[m]);
            double[] a = new double[B], c = new double[B];
            for (int b = 0; b < B; b++) { a[b] = v50[m][b] - v50[base][b]; c[b] = v95[m][b] - v95[base][b]; }
            double da = e50[m] - e50[base], dc = e95[m] - e95[base];
            double[] ca = basicCi(da, a), cc = basicCi(dc, c);
            r.d50[m] = new double[]{da, ca[0], ca[1]};
            r.d95[m] = new double[]{dc, cc[0], cc[1]};
            r.p50[m] = m == base ? 1 : pCentered(da, a);
            r.p95[m] = m == base ? 1 : pCentered(dc, c);
        }
        return r;
    }

    static double[] basicCi(double est, double[] boot) {
        return new double[]{2 * est - pct(boot, 97.5), 2 * est - pct(boot, 2.5)};
    }

    /** p-value 2 phía của bootstrap đã dịch tâm: tỉ lệ |d* − d| ≥ |d|. */
    static double pCentered(double est, double[] boot) {
        int k = 0, n = 0;
        for (double v : boot) {
            if (Double.isNaN(v)) continue;
            n++;
            if (Math.abs(v - est) >= Math.abs(est)) k++;
        }
        return n == 0 ? Double.NaN : k / (double) n;
    }

    static double mean(double[] a) {
        double s = 0; int n = 0;
        for (double v : a) if (!Double.isNaN(v)) { s += v; n++; }
        return n == 0 ? Double.NaN : s / n;
    }

    /** Phân vị q (0..100), bỏ NaN. */
    static double pct(double[] a, double q) {
        double[] s = Arrays.stream(a).filter(v -> !Double.isNaN(v)).sorted().toArray();
        if (s.length == 0) return Double.NaN;
        double pos = q / 100.0 * (s.length - 1);
        int lo = (int) Math.floor(pos), hi = (int) Math.ceil(pos);
        return s[lo] + (s[hi] - s[lo]) * (pos - lo);
    }

    static double pTwoSided(double[] diff) {
        int le = 0, ge = 0, n = 0;
        for (double d : diff) {
            if (Double.isNaN(d)) continue;
            n++;
            if (d <= 0) le++;
            if (d >= 0) ge++;
        }
        if (n == 0) return Double.NaN;
        return Math.min(1.0, 2.0 * Math.min(le, ge) / n);
    }

    public static String pct(double v) {
        return Double.isNaN(v) ? "–" : String.format(Locale.US, "%.1f%%", v * 100);
    }
}
