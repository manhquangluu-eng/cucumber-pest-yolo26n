package com.example.demo_xe;

import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.AssetManager;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

/**
 * Đọc danh sách model từ assets/models/models.json.
 * Nếu không có file json (hoặc thiếu mục), tự quét các thư mục con của assets/models
 * có chứa file *.tflite. Lưu model đang chọn vào SharedPreferences.
 */
public final class ModelRegistry {

    private static final String TAG = "ModelRegistry";
    public static final String MODELS_ROOT = "models";
    private static final String PREFS = "model_prefs";
    private static final String KEY_SELECTED = "selected_model";
    private static final String KEY_RECORD = "record_screen";

    private static List<ModelInfo> cache;
    private static String defaultId;

    private ModelRegistry() {}

    public static synchronized List<ModelInfo> getModels(Context context) {
        if (cache != null) return cache;
        List<ModelInfo> list = new ArrayList<>();
        AssetManager am = context.getAssets();

        // 1) Đọc models.json
        try {
            String json = readAssetText(am, MODELS_ROOT + "/models.json");
            JSONObject root = new JSONObject(json);
            defaultId = root.optString("default", null);
            JSONArray arr = root.optJSONArray("models");
            if (arr != null) {
                for (int i = 0; i < arr.length(); i++) {
                    JSONObject o = arr.getJSONObject(i);
                    String id = o.getString("id");
                    String dir = o.optString("dir", MODELS_ROOT + "/" + id);
                    String modelFile = o.optString("model", dir + "/model.tflite");
                    String labelFile = o.optString("labels", dir + "/labels.txt");
                    if (!assetExists(am, modelFile)) {
                        Log.w(TAG, "Bỏ qua " + id + ": không thấy " + modelFile);
                        continue;
                    }
                    list.add(new ModelInfo(id,
                            o.optString("name", id),
                            o.optString("short", id),
                            modelFile, labelFile,
                            o.optString("description", "")));
                }
            }
        } catch (Exception e) {
            Log.w(TAG, "Không đọc được models.json, chuyển sang tự quét thư mục", e);
        }

        // 2) Tự quét thêm các thư mục chưa khai báo
        try {
            String[] dirs = am.list(MODELS_ROOT);
            if (dirs != null) {
                Arrays.sort(dirs);
                for (String d : dirs) {
                    if (d.contains(".")) continue; // file, không phải thư mục
                    if (findById(list, d) != null) continue;
                    String[] files = am.list(MODELS_ROOT + "/" + d);
                    if (files == null) continue;
                    String tflite = null;
                    for (String f : files) if (f.endsWith(".tflite")) { tflite = f; break; }
                    if (tflite == null) continue;
                    String base = MODELS_ROOT + "/" + d + "/";
                    list.add(new ModelInfo(d, d, d, base + tflite, base + "labels.txt", ""));
                }
            }
        } catch (IOException e) {
            Log.e(TAG, "Lỗi quét assets/models", e);
        }

        cache = Collections.unmodifiableList(list);
        return cache;
    }

    /** id của model mặc định ("default" trong models.json) – dùng làm model GỐC khi so sánh. */
    public static String getDefaultId(Context context) {
        getModels(context);
        return defaultId;
    }

    public static ModelInfo findById(List<ModelInfo> list, String id) {
        if (id == null) return null;
        for (ModelInfo m : list) if (m.id.equals(id)) return m;
        return null;
    }

    public static ModelInfo getSelected(Context context) {
        List<ModelInfo> list = getModels(context);
        if (list.isEmpty()) return null;
        String id = prefs(context).getString(KEY_SELECTED, defaultId);
        ModelInfo m = findById(list, id);
        return m != null ? m : list.get(0);
    }

    public static void setSelected(Context context, String id) {
        prefs(context).edit().putString(KEY_SELECTED, id).apply();
    }

    public static boolean isScreenRecordEnabled(Context context) {
        return prefs(context).getBoolean(KEY_RECORD, false);
    }

    public static void setScreenRecordEnabled(Context context, boolean enabled) {
        prefs(context).edit().putBoolean(KEY_RECORD, enabled).apply();
    }

    private static SharedPreferences prefs(Context c) {
        return c.getApplicationContext().getSharedPreferences(PREFS, Context.MODE_PRIVATE);
    }

    static boolean assetExists(AssetManager am, String path) {
        try (InputStream ignored = am.open(path)) {
            return true;
        } catch (IOException e) {
            return false;
        }
    }

    static String readAssetText(AssetManager am, String path) throws IOException {
        try (InputStream in = am.open(path)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int n;
            while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        }
    }
}
