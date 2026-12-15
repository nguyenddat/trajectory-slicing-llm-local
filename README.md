# Chạy thí nghiệm trajectory slicing với Ollama hoặc API tương thích OpenAI

Đây là bản rút gọn của `trajectory-slicing-code` để chạy Qwen, DeepSeek và GLM
trên máy GPU. Cấu trúc module trong `src/`, dữ liệu `data/gold/`, cấu hình thí
nghiệm và định dạng kết quả tương thích với project gốc. Chạy từng model bằng
`run-with-gpu.sh`; script tự khởi động Ollama trong Docker.

Ollama dùng `src/run_local.py`. Các endpoint hỗ trợ Chat Completions dùng `src/run_openai.py`.

Xem [DEPLOY.md](DEPLOY.md) để biết cách dùng Git, Git LFS, clone lên máy GPU và
đẩy kết quả về GitHub.

## Chạy qua API tương thích OpenAI

Với Docker, đặt khóa trong `.env` hoặc export biến môi trường tương ứng. Build image
từ thư mục dự án rồi chọn một lệnh chạy theo thứ tự `BASE_URL MODEL_NAME`.

```bash
docker build -t trajectory-slicing-llm-local .

# OpenRouter (OPENROUTER_API_KEY)
bash run-with-api.sh https://openrouter.ai/api/v1 openai/gpt-4o-mini-2024-07-18

# OpenAI (OPENAI_API_KEY)
bash run-with-api.sh https://api.openai.com/v1 gpt-4o-mini
```

Script chạy trực tiếp qua API, không cần GPU hay Ollama. Kết quả được lưu trong `outputs/`.

### Chạy trực tiếp bằng Python

Cài thư viện từ `requirements.txt` và đặt `OPENAI_API_KEY` trong `.env` hoặc biến
môi trường. Có thể truyền `--api-key` trực tiếp nhưng khóa có thể lưu trong lịch sử lệnh.

```bash
python src/run_openai.py --model_name gpt-4.1-mini --base_url https://api.openai.com/v1
python src/run_openai.py --model_name vendor/model --base_url https://gateway.example/v1
```

Mặc định runner chạy ngay 20 cấu hình All-at-once và 16 cấu hình Step-by-step trên toàn bộ
dữ liệu. Một mẫu có thể phát sinh nhiều request tính phí. Chỉ dùng endpoint được phép
nhận dữ liệu và khóa API tương ứng. URL mặc định là `https://api.openai.com/v1`.
Client tự thêm `/chat/completions`. Chạy lại cùng model và URL để tiếp tục từ checkpoint
trong `outputs/experiments/e001_latency_accuracy_tradeoff/openai-<model>-<hash-url>/predictions/`.
Endpoint quản lý giới hạn context nên runner ghi `context_length` là `null`.

### GPT-4o mini qua OpenRouter

Đặt `OPENROUTER_API_KEY` trong `.env` rồi chạy

```bash
python src/run_openai.py --model_name openai/gpt-4o-mini-2024-07-18 --base_url https://openrouter.ai/api/v1
```

Riêng `gpt-4o-mini` và `gpt-4o-mini-2024-07-18` (có hoặc không có tiền tố `openai/`)
chỉ chạy Step-by-step với cửa sổ centered, past và future ở các độ dài 5, 7, 9, 11, 13.
Trong `trajectory-slicing-code/src/results`, 20 cấu hình All-at-once và Step-by-step
không slicing đã chạy qua đủ 476 mẫu. Runner bỏ qua cả các lỗi cũ trong 21 cấu hình này.
Các file `fixed_step_N__step_by_step.json` cũ không được tính là cửa sổ centered.

`data/gpt-4o-mini-2024-07-18.json` lưu 216 dự đoán và 9 mẫu vượt context từ hai file
`fixed_step_centered_{5,7}__step_by_step.json` của model ngày 2024-07-18. Runner dùng lại
các mẫu khớp SHA-256 cho mọi tên trên, kể cả khi đổi endpoint. Với dữ liệu hiện tại,
lần đầu còn 254 mẫu centered 5, 473 mẫu centered 7 và 13 × 476 mẫu khác, tổng 6.915 lượt.

## Chuẩn bị trên máy GPU Linux

Cài Docker, Git LFS và NVIDIA driver trên máy GPU. Với Ubuntu/Debian, cài
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
trên **host** rồi cấu hình Docker:

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
docker run --rm --gpus all ubuntu nvidia-smi
```

Với distro khác, xem hướng dẫn NVIDIA ở link trên. Sau đó chạy trong thư mục
project trên máy GPU để bind mount trỏ đến `outputs/` của máy đó:

```bash
git lfs pull
docker build -t trajectory-slicing-llm-local .
bash run-with-gpu.sh qwen3:32b --dryrun
```

Dry run đọc dữ liệu và checkpoint hiện có, in số lượt còn phải chạy cho từng
cấu hình, không gọi model và không ghi file. Nếu chưa có checkpoint, runner
hiển thị toàn bộ lượt cần chạy; khi chạy thật sẽ tự tạo checkpoint mới. Nếu đã
có file kết quả nhưng thiếu `index.json`, hoặc index trỏ đến file kết quả của
cấu hình đang dùng không tồn tại, runner báo lỗi để tránh làm mất tiến độ.

## Chạy Ollama trong Docker với GPU NVIDIA

Trên Windows với Docker Desktop, chạy các lệnh Bash bằng Git Bash. Script giữ
nguyên đường dẫn volume bên trong container để Git Bash không đổi sang đường dẫn Windows.

Chạy từng model một:

```bash
bash run-with-gpu.sh qwen3:32b
bash run-with-gpu.sh deepseek-r1:32b
bash run-with-gpu.sh glm-4.7-flash:q8_0
```

Script kiểm tra `--gpus all` bằng `nvidia-smi`, khởi động image Ollama chính
thức, tải model vào Docker volume lưu lâu dài, rồi kiểm tra model có dùng VRAM
ở context đã chọn trước khi chạy thí nghiệm. Nếu model chỉ chạy trên CPU,
script dừng và báo lỗi. Nếu model dùng cả RAM lẫn VRAM, script in mức sử dụng
và tiếp tục chạy. Khi job kết thúc, container Ollama
được dừng nhưng model đã tải và kết quả vẫn còn.

## Kết quả và tiếp tục khi bị ngắt

Chạy job bằng `bash run-with-gpu.sh qwen3:32b`. Log in tiến độ sau
từng sample. Nhấn `Ctrl+C` để dừng; container tự thoát khi job xong. Chạy lại
cùng lệnh để tiếp tục từ checkpoint.

Xem tiến độ ngay trong terminal chạy job, hoặc từ terminal khác khi job đang chạy:

```bash
docker ps --filter ancestor=trajectory-slicing-llm-local
docker logs -f <container_id>
```

Script bind mount thư mục `outputs/` của project vào `/app/outputs`
trong container. Kết quả được lưu sau mỗi sample tại:

```text
outputs/experiments/e001_latency_accuracy_tradeoff/<model>/predictions/
```

Project đã có checkpoint của cả ba model. Chạy lại cùng lệnh để tiếp tục:
sample `complete` được bỏ qua, sample `failed` được thử lại. Sample
`token_limit_exceeded` chỉ được thử lại khi tăng context của model trong
`DEFAULT_CONTEXT_LENGTHS` ở `src/run_local.py`. Nếu Ollama
mất kết nối giữa chừng, job dừng và giữ checkpoint hiện có. Mỗi model có khóa
để tránh hai runner cùng ghi một bộ kết quả. Container tự thoát khi quét xong;
nếu vẫn còn sample `failed`, lệnh trả mã lỗi khác 0.

Runner đối chiếu model, tên/đối số slicing và phương pháp attribution với cả
index lẫn file kết quả; cấu hình không khớp sẽ báo lỗi trước khi ghi đè.
Sample mới lưu `trajectory_sha256`; nội dung thay đổi sẽ được chạy lại.
Checkpoint cũ chưa có fingerprint được đối chiếu với bộ 476 trajectory đã
xác nhận trong cache 4o-mini. Sample cũ không có dữ liệu tham chiếu sẽ được
chạy lại, thay vì mặc nhiên coi là đã hoàn tất.

CLI nhận tên model, tùy chọn `--url` và `--dryrun`. URL mặc định là
`http://localhost:11434`. Context được chọn theo model: Qwen `32768`, DeepSeek
`131072`, GLM `202752`; model khác dùng `32768`. Context lớn cần thêm VRAM.
Tên model phải khớp chính xác với model có trong Ollama. Chạy thật luôn kiểm
tra model có dùng GPU trước khi xử lý sample.

Cần Ollama **0.12.6 trở lên**. Runner gửi `truncate=false` và `shift=false`
để prompt quá dài được báo lỗi thay vì âm thầm cắt ngữ cảnh; lỗi này được lưu
thành `token_limit_exceeded`. Nếu image Ollama trên host quá cũ, cập nhật bằng
`docker pull ollama/ollama` trước khi dùng `run-with-gpu.sh`.

Chi phí bao gồm cả lượt gọi model để sửa JSON (tối đa một lần). Runner ưu tiên
usage metadata, rồi số liệu trong response metadata. Nếu server vẫn không
cung cấp đủ số token, prediction tiếp tục được lưu nhưng
`usage_missing_calls > 0`; token tổng lúc đó chỉ gồm phần đo được, không nên
coi là tổng chi phí đầy đủ khi tổng hợp nghiên cứu.

## Dữ liệu và Git LFS

Các file trong `data/gold/` là toàn bộ dữ liệu đầu vào cần thiết. File Trace
Elephant 231 MB được quản lý bằng Git LFS; các JSONL và checkpoint nhỏ dùng Git
thường. Sau khi clone, chạy `git lfs pull` trước khi build image. Docker build
sẽ từ chối nếu file lớn vẫn chỉ là LFS pointer.

Không cần `.env` hay thông tin xác thực Cloud Run để chạy Ollama local.
Phần **step-by-step** chạy baseline `no_slicing` và fixed-step với ba
hướng `centered`, `past`, `future`, mỗi hướng dùng 5, 7, 9, 11, 13 bước
(tổng cộng 16 cấu hình, không trùng lặp). Step-by-step không dùng semantic hay
LLM slicing.

Trước step-by-step, runner chạy bổ sung all-at-once theo backlog riêng của model:

- Qwen: `llm_based` (còn 6 sample lỗi trong checkpoint hiện tại).
- DeepSeek: cả 20 settings all-at-once không dùng transformer.
- GLM: 9 settings còn thiếu/lỗi: `no_slicing`, `fixed_step_9`,
  `fixed_step_5_overlap2`, `fixed_step_9_overlap4`, `llm_based`, hai settings
  C99 BOW và hai settings TextTiling BOW.

Danh sách nằm trong `ALL_AT_ONCE_BACKLOG` ở `src/run_local.py`. Runner bỏ qua
sample đã complete và token-limit ở cùng context; chỉ chạy sample thiếu, lỗi,
hoặc token-limit cần thử lại khi context tăng. Model khác chỉ chạy step-by-step.
Checkpoint cũ vẫn được giữ nguyên; runner chỉ kiểm tra file của các cấu hình
đang dùng, nên checkpoint của cấu hình đã bỏ không chặn việc resume.

All-at-once dùng lại ranh giới slice C99/TextTiling BOW từ lần chạy 4o-mini
trước đó. Bốn file trong `data/slice_cache/` chứa đủ 476 trajectory/cấu hình,
cả bản thường và `extra_context1`. Cache được đóng gói vào Docker image;
không cần mang theo project `trajectory-slicing-code`.

Runner chỉ dùng cache khi tên/các tham số slicing, SHA-256 của trajectory và
phạm vi slice đều hợp lệ. Nếu dữ liệu thay đổi hoặc thiếu cache, runner tự
slicing lại. Dry run hiển thị số trajectory pending có slice cache; kết quả
all-at-once ghi `slice_cache_used` để phân biệt. LLM slicing vẫn chạy theo
model tương ứng, không dùng ranh giới do 4o-mini tạo.

Có thể chạy dry run trực tiếp bằng môi trường Python đã cài `requirements.txt`,
không cần Ollama hay GPU:

```bash
python src/run_local.py qwen3:32b --dryrun
```

Để dùng Ollama trên máy khác, truyền `--url` khi chạy trực tiếp hoặc dùng
`run-docker.sh` (script `run-with-gpu.sh` tự quản lý Ollama riêng):

```bash
python src/run_local.py qwen3:32b --url http://gpu-server:11434
bash run-docker.sh qwen3:32b --url http://gpu-server:11434
```

Sau khi cập nhật code, build lại Docker image trước khi dùng các script Docker.
