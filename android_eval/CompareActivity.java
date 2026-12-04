package com.example.demo_xe;

import android.content.ContentResolver;
import android.content.Intent;
import android.database.Cursor;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.Typeface;
import android.media.ExifInterface;
import android.net.Uri;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.provider.DocumentsContract;
import android.provider.OpenableColumns;
import android.util.Log;
import android.util.TypedValue;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.SeekBar;
import android.widget.TableLayout;
import android.widget.TableRow;
import android.widget.TextView;
import android.widget.Toast;

import androidx.activity.result.ActivityResultLauncher;
import androidx.activity.result.contract.ActivityResultContracts;
import androidx.appcompat.app.AppCompatActivity;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * So sánh / đánh giá các model trên tập ảnh do người dùng chọn.
 * Tất cả model trong assets/models đều được chạy trên cùng ảnh, cùng tiền xử lý.
 */
public class CompareActivity extends AppCompatActivity {

    private static final String TAG = "Compare";
    private static final int MAX_SIDE = 1280;     // giới hạn cạnh ảnh khi giải mã
    private static final int THUMB_SIDE = 480;    // ảnh xem trước
    private static final int MAX_THUMBS = 40;     // số ảnh hiển thị kết quả trực quan
    private static final int WARMUP = 5;
    private static final int SPEED_RUNS = 30;
    private static final int GOOD = 0xFF2E9D4A;

    private Button btnPickFiles, btnPickFolder, btnClear, btnRun, btnSpeed, btnShare;
    private TextView selectedInfo, progressText, confLabel, conclusion;
    private ProgressBar progress;
    private SeekBar seekConf;
    private LinearLayout summaryContainer, imagesContainer;

    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private final Handler ui = new Handler(Looper.getMainLooper());

    private List<ModelInfo> models;
    private final List<Detector> detectors = new ArrayList<>();

    // Dữ liệu đã chọn (chỉ truy cập trên worker, hoặc UI khi không chạy)
    private final List<Uri> imageUris = new ArrayList<>();
    private final Map<Uri, String> names = new HashMap<>();
    private final Map<String, Uri> labelUris = new HashMap<>();

    // Kết quả
    private final List<Evaluator.Sample> samples = new ArrayList<>();
    private final List<Bitmap> thumbs = new ArrayList<>();
    private double[][] speedOnly = null;       // kết quả "chỉ đo tốc độ"
    private String speedOnlySource = "";
    private List<String> labels = new ArrayList<>();
    private float conf = Detector.DEFAULT_CONF;
    private volatile boolean running = false;
    private final StringBuilder report = new StringBuilder();
    private Evaluator.Boot boot = null;     // khoảng tin cậy bootstrap (tính trên worker sau khi chạy xong)
    private int baseIdx = 0;                 // model gốc để so sánh chênh lệch (mục "default" trong models.json)
    private int bootNc = 0;

    private final ActivityResultLauncher<String[]> pickFiles =
            registerForActivityResult(new ActivityResultContracts.OpenMultipleDocuments(), uris -> {
                if (uris == null || uris.isEmpty()) return;
                worker.execute(() -> {
                    for (Uri u : uris) addFile(u, queryName(u), null);
                    ui.post(this::updateSelectedInfo);
                });
            });

    private final ActivityResultLauncher<Uri> pickFolder =
            registerForActivityResult(new ActivityResultContracts.OpenDocumentTree(), tree -> {
                if (tree == null) return;
                setBusy(true, "Đang quét thư mục…");
                worker.execute(() -> {
                    try {
                        scanTree(tree, DocumentsContract.getTreeDocumentId(tree), 0);
                    } catch (Exception e) {
                        Log.e(TAG, "Lỗi quét thư mục", e);
                    }
                    ui.post(() -> {
                        setBusy(false, "");
                        updateSelectedInfo();
                    });
                });
            });

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        setContentView(R.layout.activity_compare);

        btnPickFiles = findViewById(R.id.btnPickFiles);
        btnPickFolder = findViewById(R.id.btnPickFolder);
        btnClear = findViewById(R.id.btnClear);
        btnRun = findViewById(R.id.btnRun);
        btnSpeed = findViewById(R.id.btnSpeed);
        btnShare = findViewById(R.id.btnShare);
        selectedInfo = findViewById(R.id.selectedInfo);
        progressText = findViewById(R.id.progressText);
        confLabel = findViewById(R.id.confLabel);
        conclusion = findViewById(R.id.conclusion);
        progress = findViewById(R.id.progress);
        seekConf = findViewById(R.id.seekConf);
        summaryContainer = findViewById(R.id.summaryContainer);
        imagesContainer = findViewById(R.id.imagesContainer);

        models = ModelRegistry.getModels(this);

        btnPickFiles.setOnClickListener(v -> pickFiles.launch(new String[]{"image/*", "text/*"}));
        btnPickFolder.setOnClickListener(v -> pickFolder.launch(null));
        btnClear.setOnClickListener(v -> {
            if (running) return;
            imageUris.clear();
            labelUris.clear();
            names.clear();
            updateSelectedInfo();
        });
        btnRun.setOnClickListener(v -> {
            if (imageUris.isEmpty()) {
                Toast.makeText(this, "Hãy chọn ảnh trước", Toast.LENGTH_SHORT).show();
                return;
            }
            setBusy(true, "Đang nạp model…");
            worker.execute(this::runEvaluation);
        });
        btnSpeed.setOnClickListener(v -> {
            setBusy(true, "Đang đo tốc độ…");
            worker.execute(this::runSpeedTest);
        });
        btnShare.setOnClickListener(v -> shareReport());

        seekConf.setProgress(Math.round(conf * 100) - 5);
        updateConfLabel();
        seekConf.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            @Override public void onProgressChanged(SeekBar s, int p, boolean fromUser) {
                conf = (p + 5) / 100f;
                updateConfLabel();
            }
            @Override public void onStartTrackingTouch(SeekBar s) {}
            @Override public void onStopTrackingTouch(SeekBar s) {
                if (!running && (!samples.isEmpty() || speedOnly != null)) render();
            }
        });
        updateSelectedInfo();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        worker.execute(() -> {
            for (Detector d : detectors) d.close();
            detectors.clear();
        });
        worker.shutdown();
    }

    // ================================================================ chọn file

    private void addFile(Uri uri, String name, String mime) {
        if (name == null) name = uri.getLastPathSegment();
        if (name == null || name.startsWith(".")) return;
        String lower = name.toLowerCase(Locale.US);
        if (lower.endsWith(".txt")) {
            if (lower.equals("classes.txt")) return;
            labelUris.put(baseName(name), uri);
        } else if (lower.matches(".*\\.(jpg|jpeg|png|bmp|webp)$") || (mime != null && mime.startsWith("image/"))) {
            if (!names.containsKey(uri)) {
                imageUris.add(uri);
                names.put(uri, name);
            }
        }
    }

    private void scanTree(Uri tree, String docId, int depth) {
        if (depth > 4) return;
        Uri children = DocumentsContract.buildChildDocumentsUriUsingTree(tree, docId);
        String[] proj = {DocumentsContract.Document.COLUMN_DOCUMENT_ID,
                DocumentsContract.Document.COLUMN_DISPLAY_NAME,
                DocumentsContract.Document.COLUMN_MIME_TYPE};
        try (Cursor c = getContentResolver().query(children, proj, null, null, null)) {
            if (c == null) return;
            while (c.moveToNext()) {
                String id = c.getString(0), name = c.getString(1), mime = c.getString(2);
                if (DocumentsContract.Document.MIME_TYPE_DIR.equals(mime)) {
                    scanTree(tree, id, depth + 1);
                } else {
                    addFile(DocumentsContract.buildDocumentUriUsingTree(tree, id), name, mime);
                }
            }
        }
    }

    private String queryName(Uri uri) {
        try (Cursor c = getContentResolver().query(uri, new String[]{OpenableColumns.DISPLAY_NAME}, null, null, null)) {
            if (c != null && c.moveToFirst()) return c.getString(0);
        } catch (Exception ignored) {
        }
        return uri.getLastPathSegment();
    }

    private static String baseName(String name) {
        int slash = name.lastIndexOf('/');
        if (slash >= 0) name = name.substring(slash + 1);
        int dot = name.lastIndexOf('.');
        return dot > 0 ? name.substring(0, dot) : name;
    }

    private int countLabeledSelection() {
        int n = 0;
        for (Uri u : imageUris) if (labelUris.containsKey(baseName(names.get(u)))) n++;
        return n;
    }

    private void updateSelectedInfo() {
        if (imageUris.isEmpty()) {
            selectedInfo.setText(labelUris.isEmpty() ? "Chưa chọn ảnh"
                    : "Có " + labelUris.size() + " file nhãn, chưa có ảnh");
        } else {
            selectedInfo.setText(String.format(Locale.US, "Đã chọn %d ảnh · %d ảnh có nhãn",
                    imageUris.size(), countLabeledSelection()));
        }
    }

    // ================================================================ chạy

    private boolean ensureDetectors() {
        if (!detectors.isEmpty()) return true;
        for (ModelInfo m : models) {
            Detector d = new Detector(this, m);
            try {
                d.setup(4);
                detectors.add(d);
            } catch (Exception e) {
                Log.e(TAG, "Không nạp được " + m.id, e);
                final String msg = "Lỗi nạp " + m.name + ": " + e.getMessage();
                ui.post(() -> Toast.makeText(this, msg, Toast.LENGTH_LONG).show());
            }
        }
        if (!detectors.isEmpty()) labels = detectors.get(0).getLabels();
        baseIdx = 0;
        String def = ModelRegistry.getDefaultId(this);
        for (int m = 0; m < detectors.size(); m++) if (detectors.get(m).info.id.equals(def)) baseIdx = m;
        return !detectors.isEmpty();
    }

    private void runEvaluation() {
        if (!ensureDetectors()) {
            ui.post(() -> setBusy(false, "Không nạp được model nào"));
            return;
        }
        for (Bitmap b : thumbs) b.recycle();
        thumbs.clear();
        samples.clear();
        speedOnly = null;
        boot = null;

        List<Uri> list = new ArrayList<>(imageUris);
        int n = list.size(), M = detectors.size();
        boolean warmed = false;
        for (int i = 0; i < n; i++) {
            Uri uri = list.get(i);
            String name = names.get(uri);
            final int idx = i;
            ui.post(() -> setProgress(idx, n, "Đang xử lý " + (idx + 1) + "/" + n + ": " + name));

            Bitmap bmp = decodeBitmap(uri);
            if (bmp == null) continue;
            if (!warmed) {
                for (Detector d : detectors) for (int k = 0; k < WARMUP; k++) d.detect(bmp, Detector.DEFAULT_CONF, Evaluator.EVAL_NMS_IOU);
                warmed = true;
            }

            List<BoundingBox> gt = null;
            Uri lu = labelUris.get(baseName(name));
            if (lu != null) gt = Evaluator.parseYoloLabels(readText(lu), labels);

            Evaluator.Sample s = new Evaluator.Sample(name, gt);
            for (int m = 0; m < M; m++) { s.dets.add(null); s.times.add(null); }
            // Xoay vòng thứ tự chạy (Latin square): mỗi model đứng ở mỗi vị trí 1/M số ảnh,
            // xen kẽ chiều thuận/ngược -> không model nào hưởng lợi từ nhiệt độ/CPU boost/bộ đệm.
            for (int k = 0; k < M; k++) {
                int m = runOrder(i, k, M);
                Detector d = detectors.get(m);
                Detector.Result timed = d.detect(bmp, Detector.DEFAULT_CONF, Evaluator.EVAL_NMS_IOU);
                Detector.Result all = d.detect(bmp, Evaluator.MIN_CONF, Evaluator.EVAL_NMS_IOU);
                s.times.set(m, new float[]{timed.preMs, timed.inferMs, timed.postMs});
                s.dets.set(m, all.boxes);
            }
            samples.add(s);
            if (thumbs.size() < MAX_THUMBS) thumbs.add(scaleTo(bmp, THUMB_SIDE));
            bmp.recycle();
        }
        // Khoảng tin cậy 95% (bootstrap theo ảnh, ghép cặp giữa các model)
        if (Evaluator.countLabeled(samples) > 0) {
            ui.post(() -> {
                progress.setIndeterminate(true);
                progressText.setText("Đang tính khoảng tin cậy 95% (bootstrap " + Evaluator.BOOT_N + " lần)…");
            });
            try {
                int nc = labels.size();
                for (Evaluator.Sample s : samples) if (s.gt != null) for (BoundingBox g : s.gt) nc = Math.max(nc, g.cls + 1);
                bootNc = nc;
                Evaluator.Prepared prep = Evaluator.prepare(samples, M, nc);
                boot = Evaluator.bootstrap(prep, baseIdx, Evaluator.BOOT_N, 12345L);
            } catch (Exception | OutOfMemoryError e) {
                Log.e(TAG, "Lỗi bootstrap", e);
                boot = null;
            }
        }
        ui.post(() -> {
            setBusy(false, "Hoàn tất " + samples.size() + " ảnh.");
            render();
        });
    }

    private void runSpeedTest() {
        if (!ensureDetectors()) {
            ui.post(() -> setBusy(false, "Không nạp được model nào"));
            return;
        }
        Bitmap bmp = null;
        if (!imageUris.isEmpty()) {
            bmp = decodeBitmap(imageUris.get(0));
            speedOnlySource = "ảnh " + names.get(imageUris.get(0));
        }
        if (bmp == null) {
            bmp = syntheticBitmap(640, 480);
            speedOnlySource = "ảnh giả lập 640×480";
        }
        int M = detectors.size();
        for (Detector d : detectors) for (int k = 0; k < WARMUP; k++) d.detect(bmp, Detector.DEFAULT_CONF, Evaluator.EVAL_NMS_IOU);
        double[][] sum = new double[M][6];
        for (int m = 0; m < M; m++) { sum[m][4] = Double.MAX_VALUE; }
        for (int r = 0; r < SPEED_RUNS; r++) {
            final int rr = r;
            ui.post(() -> setProgress(rr, SPEED_RUNS, "Lần chạy " + (rr + 1) + "/" + SPEED_RUNS));
            for (int k = 0; k < M; k++) {
                int m = runOrder(r, k, M);
                Detector.Result res = detectors.get(m).detect(bmp, Detector.DEFAULT_CONF, Evaluator.EVAL_NMS_IOU);
                sum[m][0] += res.preMs; sum[m][1] += res.inferMs; sum[m][2] += res.postMs; sum[m][3] += res.totalMs();
                sum[m][4] = Math.min(sum[m][4], res.inferMs);
                sum[m][5] = Math.max(sum[m][5], res.inferMs);
            }
        }
        for (int m = 0; m < M; m++) for (int j = 0; j < 4; j++) sum[m][j] /= SPEED_RUNS;
        bmp.recycle();
        speedOnly = sum;
        ui.post(() -> {
            setBusy(false, "Đã đo " + SPEED_RUNS + " lần/model trên " + speedOnlySource + ".");
            render();
        });
    }

    /** Thứ tự chạy model thứ k ở lượt i: xoay vòng + đảo chiều mỗi M lượt. */
    static int runOrder(int i, int k, int M) {
        boolean rev = (i / M) % 2 == 1;
        int pos = rev ? (M - 1 - k) : k;
        return (pos + i) % M;
    }

    // ================================================================ hiển thị

    private static class Row {
        final String label;
        final String[] cells;
        final double[] vals;
        final int rule; // 1: cao hơn tốt hơn, -1: thấp hơn tốt hơn, 0: không so sánh

        Row(String label, String[] cells, double[] vals, int rule) {
            this.label = label; this.cells = cells; this.vals = vals; this.rule = rule;
        }
    }

    private void render() {
        summaryContainer.removeAllViews();
        imagesContainer.removeAllViews();
        report.setLength(0);
        int M = detectors.size();
        if (M == 0) return;

        String time = new SimpleDateFormat("dd/MM/yyyy HH:mm", Locale.US).format(new Date());
        report.append("BÁO CÁO SO SÁNH MODEL – ").append(time).append('\n');
        report.append("Thiết bị: ").append(android.os.Build.MANUFACTURER).append(' ').append(android.os.Build.MODEL)
                .append(" (Android ").append(android.os.Build.VERSION.RELEASE).append(")\n");

        String[] header = new String[M];
        for (int m = 0; m < M; m++) header[m] = detectors.get(m).info.shortName;
        report.append(String.format(Locale.US,
                "Giao thức: cùng ảnh, cùng tiền xử lý (letterbox 114), CPU 4 luồng, warm-up %d lần/model, "
                        + "thứ tự chạy xoay vòng; NMS IoU %.1f; mAP tính từ conf ≥ %.3f; P/R/F1 tại conf đã chọn, ghép cặp IoU %.1f; "
                        + "model gốc để so sánh: %s\n",
                WARMUP, Evaluator.EVAL_NMS_IOU, Evaluator.MIN_CONF, Evaluator.MATCH_IOU, header[baseIdx]));

        // 1. Thông tin model
        List<Row> rows = new ArrayList<>();
        rows.add(row("Kích thước file", M, m -> String.format(Locale.US, "%.2f MB", detectors.get(m).getModelBytes() / 1048576.0),
                m -> detectors.get(m).getModelBytes(), -1));
        rows.add(row("File model", M, m -> fileName(detectors.get(m).info.modelPath), null, 0));
        rows.add(row("Đầu vào", M, m -> detectors.get(m).inputDescription(), null, 0));
        rows.add(row("Đầu ra", M, m -> detectors.get(m).outputDescription(), null, 0));
        rows.add(row("Số anchor", M, m -> String.valueOf(detectors.get(m).getNumAnchors()), null, 0));
        rows.add(row("Số lớp", M, m -> String.valueOf(detectors.get(m).getLabels().size()), null, 0));
        addTable("Thông tin model", header, rows);

        if (speedOnly != null && samples.isEmpty()) {
            addTable("Tốc độ (" + SPEED_RUNS + " lần chạy, " + speedOnlySource + ")", header, speedRows(speedOnly, M));
            String c = speedConclusion(speedOnly, M);
            conclusion.setText(c);
            report.append("\nKẾT LUẬN\n").append(c).append('\n');
            btnShare.setVisibility(View.VISIBLE);
            return;
        }
        if (samples.isEmpty()) return;

        int N = samples.size();
        int labeled = Evaluator.countLabeled(samples);
        int nc = labels.size();
        for (Evaluator.Sample s : samples) if (s.gt != null) for (BoundingBox g : s.gt) nc = Math.max(nc, g.cls + 1);
        final int NC = nc;
        report.append("Số ảnh: ").append(N).append(" (có nhãn: ").append(labeled).append(") · Ngưỡng tin cậy: ")
                .append(String.format(Locale.US, "%.2f", conf)).append('\n');

        // 2. Tốc độ
        double[][] t = new double[M][];
        for (int m = 0; m < M; m++) t[m] = Evaluator.timing(samples, m);
        addTable("Tốc độ trung bình / ảnh (" + N + " ảnh)", header, speedRows(t, M));

        // 3. Kết quả nhận dạng
        int[] total = new int[M];
        double[] avgConf = new double[M];
        int[] withDet = new int[M];
        int[][] perClass = new int[M][NC];
        for (int m = 0; m < M; m++) {
            double cs = 0;
            for (Evaluator.Sample s : samples) {
                List<BoundingBox> d = Evaluator.filter(s.dets.get(m), conf);
                total[m] += d.size();
                if (!d.isEmpty()) withDet[m]++;
                for (BoundingBox b : d) {
                    cs += b.cnf;
                    if (b.cls >= 0 && b.cls < NC) perClass[m][b.cls]++;
                }
            }
            avgConf[m] = total[m] == 0 ? 0 : cs / total[m];
        }
        rows = new ArrayList<>();
        rows.add(row("Tổng số đối tượng", M, m -> String.valueOf(total[m]), null, 0));
        rows.add(row("TB đối tượng / ảnh", M, m -> String.format(Locale.US, "%.2f", total[m] / (double) N), null, 0));
        rows.add(row("Độ tin cậy TB", M, m -> String.format(Locale.US, "%.3f", avgConf[m]), m -> avgConf[m], 1));
        rows.add(row("Ảnh có phát hiện", M, m -> withDet[m] + "/" + N, null, 0));
        addTable("Kết quả nhận dạng (conf ≥ " + String.format(Locale.US, "%.2f", conf) + ")", header, rows);

        // 4. Độ chính xác (nếu có nhãn)
        double[] map50 = new double[M], map5095 = new double[M], f1 = new double[M], rec = new double[M], prec = new double[M];
        if (labeled > 0) {
            Evaluator.Prf[] prf = new Evaluator.Prf[M];
            double[][] ap = new double[M][];
            for (int m = 0; m < M; m++) {
                prf[m] = Evaluator.prf(samples, m, conf, Evaluator.MATCH_IOU);
                ap[m] = Evaluator.apPerClass(samples, m, NC, 0.5f);
                map50[m] = Evaluator.nanMean(ap[m]);
                map5095[m] = Evaluator.map5095(samples, m, NC);
                f1[m] = prf[m].f1(); rec[m] = prf[m].recall(); prec[m] = prf[m].precision();
            }
            rows = new ArrayList<>();
            rows.add(row("Precision", M, m -> Evaluator.pct(prec[m]), m -> prec[m], 1));
            rows.add(row("Recall", M, m -> Evaluator.pct(rec[m]), m -> rec[m], 1));
            rows.add(row("F1-score", M, m -> Evaluator.pct(f1[m]), m -> f1[m], 1));
            rows.add(row("mAP@0.5", M, m -> Evaluator.pct(map50[m]), m -> map50[m], 1));
            rows.add(row("mAP@0.5:0.95", M, m -> Evaluator.pct(map5095[m]), m -> map5095[m], 1));
            rows.add(row("TP / FP / FN", M, m -> prf[m].tp + " / " + prf[m].fp + " / " + prf[m].fn, null, 0));
            addTable("Độ chính xác so với nhãn (" + labeled + " ảnh, IoU 0.5)", header, rows);

            int[] gtCount = Evaluator.gtCountPerClass(samples, NC);
            rows = new ArrayList<>();
            for (int c = 0; c < NC; c++) {
                if (gtCount[c] == 0) continue;
                final int cc = c;
                rows.add(row(className(c) + " (" + gtCount[c] + ")", M,
                        m -> Evaluator.pct(ap[m][cc]), m -> ap[m][cc], 1));
            }
            addTable("AP@0.5 theo lớp (số nhãn thật)", header, rows);

            if (boot != null) {
                final Evaluator.Boot bt = boot;
                rows = new ArrayList<>();
                rows.add(row("mAP@0.5 [KTC 95%]", M, m -> ci(map50[m], bt.ci50[m]), null, 0));
                rows.add(row("mAP@0.5:0.95 [KTC 95%]", M, m -> ci(map5095[m], bt.ci95[m]), null, 0));
                addTable("Khoảng tin cậy 95% (bootstrap " + bt.B + " lần theo ảnh)", header, rows);

                rows = new ArrayList<>();
                rows.add(row("Δ mAP@0.5", M, m -> m == baseIdx ? "(gốc)" : diff(bt.d50[m], bt.p50[m]), null, 0));
                rows.add(row("Δ mAP@0.5:0.95", M, m -> m == baseIdx ? "(gốc)" : diff(bt.d95[m], bt.p95[m]), null, 0));
                rows.add(row("Kết luận (mAP@0.5:0.95)", M, m -> m == baseIdx ? "–" : verdict(bt.d95[m]), null, 0));
                addTable("Chênh lệch so với " + header[baseIdx] + " (ghép cặp trên cùng ảnh)", header, rows);
            }
        } else {
            rows = new ArrayList<>();
            for (int c = 0; c < NC; c++) {
                final int cc = c;
                rows.add(row(className(c), M, m -> String.valueOf(perClass[m][cc]), null, 0));
            }
            addTable("Số đối tượng theo lớp", header, rows);
        }

        // 5. Độ trùng khớp giữa các model
        if (M >= 2) {
            StringBuilder sb = new StringBuilder();
            for (int a = 0; a < M; a++)
                for (int b = a + 1; b < M; b++)
                    sb.append(String.format(Locale.US, "%s ↔ %s: %s đối tượng trùng nhau (cùng lớp, IoU ≥ 0.5)\n",
                            header[a], header[b], Evaluator.pct(Evaluator.agreement(samples, a, b, conf))));
            addText("Độ trùng khớp giữa các model", sb.toString().trim());
        }

        // 6. Kết luận
        String c = conclusionText(M, header, t, labeled, map50, map5095, f1, rec, prec, total);
        conclusion.setText(c);
        report.append("\nKẾT LUẬN\n").append(c).append('\n');
        btnShare.setVisibility(View.VISIBLE);

        // 7. Ảnh minh hoạ
        renderImages(M, header);
    }

    private List<Row> speedRows(double[][] t, int M) {
        List<Row> rows = new ArrayList<>();
        rows.add(speedRow("Tiền xử lý", M, m -> t[m][0], -1, false));
        rows.add(speedRow("Suy luận", M, m -> t[m][1], -1, false));
        rows.add(speedRow("Hậu xử lý (NMS)", M, m -> t[m][2], -1, false));
        rows.add(speedRow("Tổng (trung bình)", M, m -> t[m][3], -1, false));
        if (t[0].length >= 8) {
            rows.add(speedRow("Suy luận (trung vị)", M, m -> t[m][6], -1, false));
            rows.add(speedRow("Tổng (trung vị)", M, m -> t[m][7], -1, false));
        }
        rows.add(speedRow("FPS ước tính", M, m -> 1000.0 / Math.max(1e-3, repTime(t[m])), 1, true));
        rows.add(row("Suy luận min–max", M, m -> String.format(Locale.US, "%.0f–%.0f ms", t[m][4], t[m][5]), null, 0));
        return rows;
    }

    /** Chỉ đánh dấu ✓ khi chênh lệch giữa các model ≥ 3% (nhỏ hơn coi là sai số đo). */
    private Row speedRow(String label, int M, NumFn v, int rule, boolean fps) {
        double mn = Double.MAX_VALUE, mx = -Double.MAX_VALUE;
        for (int m = 0; m < M; m++) { mn = Math.min(mn, v.get(m)); mx = Math.max(mx, v.get(m)); }
        boolean tie = mx <= 0 || (mx - mn) / mx < 0.03;
        return row(label, M, m -> fps ? String.format(Locale.US, "%.1f", v.get(m)) : ms(v.get(m)),
                tie ? null : v, tie ? 0 : rule);
    }

    /** Thời gian đại diện: trung vị tổng (nếu có), ít bị ảnh hưởng bởi vài lần chạy bất thường. */
    private static double repTime(double[] t) {
        return t.length >= 8 && t[7] > 0 ? t[7] : t[3];
    }

    private String speedConclusion(double[][] t, int M) {
        if (M < 2) return "";
        double fastest = Double.MAX_VALUE, slowest = 0;
        int fast = 0;
        for (int m = 0; m < M; m++) {
            double v = repTime(t[m]);
            if (v < fastest) { fastest = v; fast = m; }
            slowest = Math.max(slowest, v);
        }
        StringBuilder sb = new StringBuilder();
        if ((slowest - fastest) / slowest < 0.03) {
            sb.append("• Tốc độ TƯƠNG ĐƯƠNG (chênh < 3%, nằm trong sai số đo): ");
            for (int m = 0; m < M; m++)
                sb.append(String.format(Locale.US, "%s %.1f ms%s", detectors.get(m).info.shortName, repTime(t[m]), m < M - 1 ? ", " : "."));
            return sb.toString();
        }
        for (int m = 0; m < M; m++) {
            if (m == fast) continue;
            sb.append(String.format(Locale.US, "• %s nhanh hơn %s %.0f%% (%.1f so với %.1f ms/ảnh).\n",
                    detectors.get(fast).info.shortName, detectors.get(m).info.shortName,
                    (repTime(t[m]) - fastest) / repTime(t[m]) * 100, fastest, repTime(t[m])));
        }
        return sb.toString().trim();
    }

    private String conclusionText(int M, String[] h, double[][] t, int labeled, double[] map50, double[] map5095,
                                  double[] f1, double[] rec, double[] prec, int[] total) {
        if (M < 2) return "";
        StringBuilder sb = new StringBuilder(speedConclusion(t, M)).append('\n');
        if (labeled > 0) {
            int bMap = argMax(map50), bMap95 = argMax(map5095), bF1 = argMax(f1), bRec = argMax(rec), bPrec = argMax(prec);
            sb.append(String.format(Locale.US, "• mAP@0.5 cao nhất: %s (%s).\n", h[bMap], Evaluator.pct(map50[bMap])));
            sb.append(String.format(Locale.US, "• mAP@0.5:0.95 cao nhất: %s (%s) – phản ánh độ khít của hộp.\n", h[bMap95], Evaluator.pct(map5095[bMap95])));
            sb.append(String.format(Locale.US, "• Recall cao nhất: %s (ít bỏ sót hơn); Precision cao nhất: %s (ít báo nhầm hơn); F1 tốt nhất: %s.\n",
                    h[bRec], h[bPrec], h[bF1]));
            if (boot != null) {
                sb.append(String.format(Locale.US, "• Kiểm định so với %s (bootstrap %d lần, ghép cặp trên cùng ảnh):\n", h[baseIdx], boot.B));
                List<String> sig = new ArrayList<>();
                for (int m = 0; m < M; m++) {
                    if (m == baseIdx) continue;
                    sb.append(String.format(Locale.US, "   – %s: Δ mAP@0.5:0.95 = %s → %s\n", h[m],
                            diff(boot.d95[m], boot.p95[m]), verdict(boot.d95[m])));
                    if (boot.d95[m][1] > 0) sig.add(h[m]);
                }
                if (sig.isEmpty()) {
                    sb.append("⇒ Chưa model nào hơn ").append(h[baseIdx])
                      .append(" một cách có ý nghĩa thống kê trên tập ảnh này; chênh lệch có thể do ngẫu nhiên.");
                } else {
                    sb.append("⇒ Tốt hơn ").append(h[baseIdx]).append(" có ý nghĩa thống kê (95%): ").append(String.join(", ", sig)).append('.');
                }
            } else {
                sb.append("⇒ Chưa tính được khoảng tin cậy – chỉ nên xem chênh lệch là tham khảo.");
            }
            if (labeled < 30) sb.append("\n(Lưu ý: mới có ").append(labeled).append(" ảnh có nhãn – nên dùng ≥ 100 ảnh để kết luận tin cậy.)");
        } else {
            sb.append("• Chưa có file nhãn nên chưa tính được độ chính xác (mAP, Precision, Recall). ")
              .append("Hãy chọn kèm file nhãn YOLO .txt cùng tên với ảnh (hoặc chọn thư mục dataset gồm images/ và labels/).");
        }
        return sb.toString().trim();
    }

    private static int argMax(double[] a) {
        int b = 0;
        for (int i = 1; i < a.length; i++) if (!Double.isNaN(a[i]) && (Double.isNaN(a[b]) || a[i] > a[b])) b = i;
        return b;
    }

    private void renderImages(int M, String[] header) {
        if (thumbs.isEmpty()) return;
        addTitle(imagesContainer, "Kết quả trực quan (" + thumbs.size() + "/" + samples.size() + " ảnh đầu)"
                + (Evaluator.countLabeled(samples) > 0 ? " · khung trắng nét đứt = nhãn thật" : ""));
        for (int i = 0; i < thumbs.size() && i < samples.size(); i++) {
            Evaluator.Sample s = samples.get(i);
            TextView name = new TextView(this);
            name.setText(s.name + (s.gt != null ? "  ·  nhãn: " + s.gt.size() + " đối tượng" : ""));
            name.setTypeface(Typeface.DEFAULT_BOLD);
            name.setPadding(0, dp(12), 0, dp(4));
            imagesContainer.addView(name);

            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            for (int m = 0; m < M; m++) {
                LinearLayout col = new LinearLayout(this);
                col.setOrientation(LinearLayout.VERTICAL);
                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                lp.setMargins(m == 0 ? 0 : dp(4), 0, 0, 0);
                List<BoundingBox> d = Evaluator.filter(s.dets.get(m), conf);
                ImageView iv = new ImageView(this);
                iv.setAdjustViewBounds(true);
                iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                iv.setImageBitmap(drawBoxes(thumbs.get(i), d, s.gt));
                col.addView(iv);
                TextView cap = new TextView(this);
                float[] tm = s.times.get(m);
                cap.setText(String.format(Locale.US, "%s · %d đối tượng · %.0f ms", header[m], d.size(), tm[0] + tm[1] + tm[2]));
                cap.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12);
                col.addView(cap);
                row.addView(col, lp);
            }
            imagesContainer.addView(row);
        }
    }

    private Bitmap drawBoxes(Bitmap src, List<BoundingBox> dets, List<BoundingBox> gt) {
        Bitmap out = src.copy(Bitmap.Config.ARGB_8888, true);
        Canvas c = new Canvas(out);
        float W = out.getWidth(), H = out.getHeight();
        float stroke = Math.max(2f, Math.min(W, H) / 160f);
        if (gt != null) {
            Paint gp = new Paint(Paint.ANTI_ALIAS_FLAG);
            gp.setStyle(Paint.Style.STROKE);
            gp.setStrokeWidth(stroke);
            gp.setColor(Color.WHITE);
            gp.setPathEffect(new DashPathEffect(new float[]{stroke * 3, stroke * 2}, 0));
            for (BoundingBox g : gt) c.drawRect(g.x1 * W, g.y1 * H, g.x2 * W, g.y2 * H, gp);
        }
        Paint bp = new Paint(Paint.ANTI_ALIAS_FLAG);
        bp.setStyle(Paint.Style.STROKE);
        bp.setStrokeWidth(stroke);
        Paint bg = new Paint();
        Paint tp = new Paint(Paint.ANTI_ALIAS_FLAG);
        tp.setColor(Color.BLACK);
        tp.setTextSize(Math.max(12f, Math.min(W, H) / 22f));
        for (BoundingBox b : dets) {
            int color = OverlayView.PALETTE[Math.abs(b.cls) % OverlayView.PALETTE.length];
            bp.setColor(color);
            bg.setColor(color);
            float l = b.x1 * W, t = b.y1 * H;
            c.drawRect(l, t, b.x2 * W, b.y2 * H, bp);
            String txt = String.format(Locale.US, "%s %.2f", b.clsName, b.cnf);
            float tw = tp.measureText(txt), th = tp.getTextSize();
            float ty = Math.max(t, th + 4);
            c.drawRect(l, ty - th - 4, l + tw + 8, ty, bg);
            c.drawText(txt, l + 4, ty - 4, tp);
        }
        return out;
    }

    // ================================================================ bảng

    private interface StrFn { String get(int m); }
    private interface NumFn { double get(int m); }

    private Row row(String label, int M, StrFn s, NumFn v, int rule) {
        String[] cells = new String[M];
        double[] vals = v == null ? null : new double[M];
        for (int m = 0; m < M; m++) {
            cells[m] = s.get(m);
            if (vals != null) vals[m] = v.get(m);
        }
        return new Row(label, cells, vals, v == null ? 0 : rule);
    }

    private void addTitle(LinearLayout parent, String title) {
        TextView tv = new TextView(this);
        tv.setText(title);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16);
        tv.setPadding(0, dp(16), 0, dp(6));
        parent.addView(tv);
    }

    private void addText(String title, String body) {
        addTitle(summaryContainer, title);
        TextView tv = new TextView(this);
        tv.setText(body);
        summaryContainer.addView(tv);
        report.append("\n== ").append(title).append(" ==\n").append(body).append('\n');
    }

    private void addTable(String title, String[] header, List<Row> rows) {
        addTitle(summaryContainer, title);
        report.append("\n== ").append(title).append(" ==\n");
        report.append("Chỉ số");
        for (String h : header) report.append(" | ").append(h);
        report.append('\n');

        TableLayout table = new TableLayout(this);
        table.setStretchAllColumns(true);
        table.setShrinkAllColumns(true);
        TableRow hr = new TableRow(this);
        hr.setBackgroundColor(0x22888888);
        hr.addView(cell("Chỉ số", true, 0));
        for (String h : header) hr.addView(cell(h, true, 0));
        table.addView(hr);

        boolean odd = false;
        for (Row r : rows) {
            TableRow tr = new TableRow(this);
            if (odd) tr.setBackgroundColor(0x0F888888);
            odd = !odd;
            tr.addView(cell(r.label, false, 0));
            int best = -1;
            if (r.rule != 0 && r.vals != null && r.vals.length > 1) {
                best = 0;
                boolean allEqual = true;
                for (int m = 1; m < r.vals.length; m++) {
                    if (r.vals[m] != r.vals[0]) allEqual = false;
                    if (Double.isNaN(r.vals[best]) || (!Double.isNaN(r.vals[m])
                            && (r.rule > 0 ? r.vals[m] > r.vals[best] : r.vals[m] < r.vals[best]))) best = m;
                }
                if (allEqual) best = -1;
            }
            report.append(r.label);
            for (int m = 0; m < r.cells.length; m++) {
                tr.addView(cell(r.cells[m], m == best, m == best ? GOOD : 0));
                report.append(" | ").append(r.cells[m]).append(m == best ? " ✓" : "");
            }
            report.append('\n');
            table.addView(tr);
        }
        summaryContainer.addView(table);
    }

    private TextView cell(String text, boolean bold, int color) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setPadding(dp(6), dp(5), dp(6), dp(5));
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13);
        if (bold) tv.setTypeface(Typeface.DEFAULT_BOLD);
        if (color != 0) tv.setTextColor(color);
        return tv;
    }

    // ================================================================ tiện ích

    private String className(int c) {
        return c < labels.size() ? labels.get(c) : "class_" + c;
    }

    private static String fileName(String path) {
        int k = path == null ? -1 : path.lastIndexOf('/');
        return k >= 0 ? path.substring(k + 1) : String.valueOf(path);
    }

    /** "45.2% [41.0–49.3]" */
    private static String ci(double v, double[] c) {
        return String.format(Locale.US, "%s [%.1f–%.1f]", Evaluator.pct(v), c[0] * 100, c[1] * 100);
    }

    /** "+1.2 [−0.8; +3.1] p=0.24" (điểm %) */
    private static String diff(double[] d, double p) {
        return String.format(Locale.US, "%+.1f [%+.1f; %+.1f] p=%.2f", d[0] * 100, d[1] * 100, d[2] * 100, p);
    }

    private static String verdict(double[] d) {
        if (d[1] > 0) return "TỐT HƠN (có ý nghĩa)";
        if (d[2] < 0) return "KÉM HƠN (có ý nghĩa)";
        return "chưa khác biệt có ý nghĩa";
    }

    private static String ms(double v) {
        return String.format(Locale.US, "%.1f ms", v);
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private void updateConfLabel() {
        confLabel.setText(String.format(Locale.US, "Ngưỡng tin cậy: %.2f (kéo để tính lại chỉ số)", conf));
    }

    private void setBusy(boolean busy, String msg) {
        running = busy;
        btnRun.setEnabled(!busy);
        btnSpeed.setEnabled(!busy);
        btnPickFiles.setEnabled(!busy);
        btnPickFolder.setEnabled(!busy);
        btnClear.setEnabled(!busy);
        progress.setVisibility(busy ? View.VISIBLE : View.GONE);
        progress.setIndeterminate(true);
        progressText.setText(msg);
    }

    private void setProgress(int i, int n, String msg) {
        progress.setIndeterminate(false);
        progress.setMax(n);
        progress.setProgress(i);
        progressText.setText(msg);
    }

    private void shareReport() {
        Intent send = new Intent(Intent.ACTION_SEND);
        send.setType("text/plain");
        send.putExtra(Intent.EXTRA_SUBJECT, "Báo cáo so sánh model YOLO26");
        send.putExtra(Intent.EXTRA_TEXT, report.toString());
        startActivity(Intent.createChooser(send, "Chia sẻ báo cáo"));
    }

    private String readText(Uri uri) {
        try (InputStream in = getContentResolver().openInputStream(uri)) {
            if (in == null) return null;
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        } catch (Exception e) {
            Log.w(TAG, "Không đọc được nhãn " + uri, e);
            return null;
        }
    }

    /** Giải mã ảnh (giới hạn cạnh MAX_SIDE) và xoay theo EXIF như Ultralytics. */
    private Bitmap decodeBitmap(Uri uri) {
        ContentResolver cr = getContentResolver();
        try {
            BitmapFactory.Options o = new BitmapFactory.Options();
            o.inJustDecodeBounds = true;
            try (InputStream in = cr.openInputStream(uri)) { BitmapFactory.decodeStream(in, null, o); }
            if (o.outWidth <= 0 || o.outHeight <= 0) return null;
            int sample = 1;
            while (Math.max(o.outWidth, o.outHeight) / (sample * 2) >= MAX_SIDE) sample *= 2;
            BitmapFactory.Options o2 = new BitmapFactory.Options();
            o2.inSampleSize = sample;
            o2.inPreferredConfig = Bitmap.Config.ARGB_8888;
            Bitmap bmp;
            try (InputStream in = cr.openInputStream(uri)) { bmp = BitmapFactory.decodeStream(in, null, o2); }
            if (bmp == null) return null;

            int orientation = ExifInterface.ORIENTATION_NORMAL;
            try (InputStream in = cr.openInputStream(uri)) {
                if (in != null) orientation = new ExifInterface(in)
                        .getAttributeInt(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_NORMAL);
            } catch (Exception ignored) {
            }
            Matrix mx = new Matrix();
            switch (orientation) {
                case ExifInterface.ORIENTATION_ROTATE_90: mx.postRotate(90); break;
                case ExifInterface.ORIENTATION_ROTATE_180: mx.postRotate(180); break;
                case ExifInterface.ORIENTATION_ROTATE_270: mx.postRotate(270); break;
                case ExifInterface.ORIENTATION_FLIP_HORIZONTAL: mx.postScale(-1, 1); break;
                case ExifInterface.ORIENTATION_FLIP_VERTICAL: mx.postScale(1, -1); break;
                default: return bmp;
            }
            Bitmap r = Bitmap.createBitmap(bmp, 0, 0, bmp.getWidth(), bmp.getHeight(), mx, true);
            if (r != bmp) bmp.recycle();
            return r;
        } catch (Exception | OutOfMemoryError e) {
            Log.e(TAG, "Không đọc được ảnh " + uri, e);
            return null;
        }
    }

    private static Bitmap scaleTo(Bitmap b, int maxSide) {
        float k = maxSide / (float) Math.max(b.getWidth(), b.getHeight());
        if (k >= 1f) return b.copy(Bitmap.Config.ARGB_8888, false); // bản sao độc lập (ảnh gốc sẽ bị recycle)
        int w = Math.max(1, Math.round(b.getWidth() * k)), h = Math.max(1, Math.round(b.getHeight() * k));
        return Bitmap.createScaledBitmap(b, w, h, true);
    }

    private static Bitmap syntheticBitmap(int w, int h) {
        Bitmap b = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888);
        int[] px = new int[w * h];
        java.util.Random r = new java.util.Random(42);
        for (int i = 0; i < px.length; i++) {
            int x = i % w, y = i / w;
            px[i] = Color.rgb((x * 255 / w + r.nextInt(30)) & 0xff, (y * 255 / h + r.nextInt(30)) & 0xff, (x + y + r.nextInt(30)) & 0xff);
        }
        b.setPixels(px, 0, w, 0, 0, w, h);
        return b;
    }
}
