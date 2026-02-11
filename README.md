<h1 align="center" font-size= 36px;><b>YOLOV8 - MÔ HÌNH NHẬN DIỆN BIỂN BÁO GIAO THÔNG</b></h1>
    
### 1. Tổng quan.
* __Mục tiêu__ : Tập trung vào việc phát triển một hệ thống có khả năng nhận diện các biển báo giao thông tại Việt Nam một cách chính xác và nhanh chóng bằng công nghệ Deep Learning.
* __Ý nghĩa__ : Dự án này đóng vai trò quan trọng trong việc nâng cao an toàn giao thông, đồng thời là nền tảng cho các công nghệ xe tự hành và hệ thống hỗ trợ lái xe hiện đại.
### 2. Dữ liệu huấn luyện.
* __Quy chuẩn__ : Mô hình được huấn luyện dựa trên danh mục 48 loại biển báo giao theo đúng quy định hiện hành của Bộ Giao thông vận tải Việt Nam.
![Ảnh 1: 48 biển báo giao thông](./assets/images/46traffic.jpg)
* __Sự đa dạng__ : Việc sử dụng dữ liệu đặc thù của Việt Nam giúp mô hình có khả năng ứng dụng cao hơn trong điều kiện hạ tầng giao thông thực tế tại địa phương.
### 3. Dữ liệu đầu vào và ra.
* __Đầu vào__ : Hệ thống chấp nhận 3 loại dữ liệu gồm hình ảnh tĩnh, video clip và luồng dữ liệu trực tiếp từ webcam.
* __Đầu ra__ : 
    * __Bounding Box__ : Khung hình chữ nhật bao quanh vị trí biển báo được phát hiện.
    * __Mã biển báo__ : Thông tin định danh loại biển báo tưng ứng.
### 4. Các mô hình hoạt động.
* __Faster R-CNN__ : Two-stage detector
    * __Cơ chế__ : Gồm hai giai đoạn là trích xuất đực trưng và đề xuất vùng (Region Proposal).
    * __Đặc điểm__ : Thường có độ chính xác cao nhưng tốc độ xử lý thấp hơn, không tối ưu cho các tác vụ cần phản hồi tức thì.
* __YOLO (You Only Look Once)__ : One-stage detector
    * __Cơ chế__ : Xư lý toàn bộ hình ảnh trongg một lần quét duy nhất.
    * __Đặc điểm__ : Ưu tiên tốc độ xử lý vượt trội và hiệu suất thực tế, rất phù hợp cho việc nhận diện biển báo khi xe đang di chuyển.
### 5. Hướng dẫn sử dụng.
* __Nguyên lý__: Tài liệu mô tả cách kết nối giữa __AI Client(Python)__ và __Server Backend (Spring boot)__. Hệ thống AI chiệu trách nhiệm nhận diện biển báo giao thông phát cảnh báo âm thanh tại chỗ và gửi dữ liệu sự kiện về Server
* __Cấu trúc dự án__:
## 1. Cấu trúc dự án (Client Side)
```text
VSR_FRONTEND_AI/
├── assets/
│   ├── model/
│   │   └── yolov8s_final.onnx  # Model AI nhận diện
│   └── sounds/                 # File âm thanh cảnh báo
│       ├── 0.mp3               # Tương ứng với class_id = 0
│       ├── 1.mp3               # Tương ứng với class_id = 1
│       └── ...
├── main.py                     # Code xử lý chính
└── README.md                   # Tài liệu hướng dẫn
```
### 2. API Contract (Giao tiếp Backend).
AI Client sẽ gửi request HTTP POST tới Java Backend mỗi khi phát hiện biển báo mới (hoặc sau khoảng thời gian delay quy định).
* Endpoint: ``POST /api/traffic-data``
* Host mặc định: http://localhost:8080 (Cần cấu hình IP Server thực tế khi deploy)
* Headers: ``Content-Type: application/json``
### 3. Định dạng JSON Request (Payload)
```text
{
    "signId": <mã định danh của biển báo (1)>,
    "confidence": <Accuracy>,
    "deviceId": <tên ID thiết bị>,
    "timestamp": <thời gian phát hiện biển báo (ms)>
}
```
### 4. Giải tích trường dữ liệu.
Dưới đây là cấu trúc chi tiết của bản tin dữ liệu khi hệ thống thực hiện nhận diện:

| Tên trường | Kiểu dữ liệu | Mô tả | Ví dụ |
| :--- | :--- | :--- | :--- |
| **signId** | Integer | ID của lớp (class) biển báo trong Model YOLO. Dùng để map với database. | `5` |
| **confidence** | Float | Độ tin cậy của AI (từ 0.0 đến 1.0). | `0.92` |
| **deviceId** | String | Định danh thiết bị gửi dữ liệu. | `"CAM_GATE_01"` |
| **timestamp** | Long | Thời gian gửi bản tin (Unix timestamp - miliseconds). | `170762829200` |

### 5. Bảng ánh xạ ID và âm thanh.
Backend cần sử dụng bảng này để ánh xạ từ ID sang tên tiếng Việt có dấu và kích hoạt file âm thanh tương ứng trên giao diện người dùng.

| ID (`signId`) | Ý nghĩa (Tiếng Việt) | Mã hiệu biển báo | File âm thanh |
| :--- | :--- | :--- | :--- |
| **0** | Cấm đi ngược chiều | 102 | `0.mp3` |
| **1** | Cấm xe ô tô | 103a | `1.mp3` |
| **2** | Cấm xe ô tô rẽ phải | 103b | `2.mp3` |
| **3** | Cấm xe ô tô rẽ trái | 103c | `3.mp3` |
| **4** | Cấm xe máy | 104 | `4.mp3` |
| **5** | Cấm xe tải | 106a | `5.mp3` |
| **6** | Cấm xe tải trên 2,5 tấn | 106b | `6.mp3` |
| **7** | Cấm người đi bộ | 112 | `7.mp3` |
| **8** | Hạn chế chiều cao | 117 | `8.mp3` |
| **9** | Cấm rẽ trái | 123a | `9.mp3` |
| **10** | Cấm rẽ phải | 123b | `10.mp3` |
| **11** | Cấm quay đầu xe | 124a | `11.mp3` |
| **12** | Cấm rẽ trái và quay đầu xe | 124c | `12.mp3` |
| **13** | Tốc độ tối đa 40 km/h | 127.40 | `13.mp3` |
| **14** | Tốc độ tối đa 50 km/h | 127.50 | `14.mp3` |
| **15** | Tốc độ tối đa 60 km/h | 127.60 | `15.mp3` |
| **16** | Tốc độ tối đa 70 km/h | 127.70 | `16.mp3` |
| **17** | Tốc độ tối đa 80 km/h | 127.80 | `17.mp3` |
| **18** | Cấm bóp còi | 128 | `18.mp3` |
| **19** | Cấm dừng xe và đỗ xe | 130 | `19.mp3` |
| **20** | Cấm đỗ xe | 131a | `20.mp3` |
| **21** | Cấm đỗ xe ngày lẻ | 131b | `21.mp3` |
| **22** | Cấm đỗ xe ngày chẵn | 131c | `22.mp3` |
| **23** | Cấm đi thẳng | 136 | `23.mp3` |
| **24** | Cấm rẽ trái và rẽ phải | 137 | `24.mp3` |
| **25** | Chỗ ngoặt nguy hiểm vòng bên trái | 201 | `25.mp3` |
| **26** | Đường bị hẹp cả hai bên | 203 | `26.mp3` |
| **27** | Đường giao nhau cùng cấp | 205 | `27.mp3` |
| **28** | Giao nhau với đường không ưu tiên | 207 | `28.mp3` |
| **29** | Giao nhau với đường ưu tiên | 208 | `29.mp3` |
| **30** | Đường có gờ giảm tốc | 221 | `30.mp3` |
| **31** | Đường người đi bộ cắt ngang | 224 | `31.mp3` |
| **32** | Trẻ em | 225 | `32.mp3` |
| **33** | Công trường | 227 | `33.mp3` |
| **34** | Đường cáp điện ở phía trên | 239a | `34.mp3` |
| **35** | Đường cáp điện ở phía trên | 239b | `35.mp3` |
| **36** | Đi chậm | 245 | `36.mp3` |
| **37** | Hướng đi phải theo (đi thẳng) | 301 | `37.mp3` |
| **38** | Hướng phải đi vòng chướng ngại vật | 302 | `38.mp3` |
| **39** | Nơi giao nhau chạy theo vòng xuyến | 303 | `39.mp3` |
| **40** | Bắt đầu đường ưu tiên | 401 | `40.mp3` |
| **41** | Hết đoạn đường ưu tiên | 402 | `41.mp3` |
| **42** | Vị trí người đi bộ sang ngang | 423 | `42.mp3` |
| **43** | Bệnh viện | 425 | `43.mp3` |
| **44** | Bến xe buýt | 434 | `44.mp3` |
| **45** | Xe kéo rơ-moóc | 443 | `45.mp3` |
| **46** | Biển báo khác 1 | other1 | `46.mp3` |
| **47** | Biển báo khác 12 | other12 | `47.mp3` |
| **48** | Biển báo khác 13 | other13 | `48.mp3` |

### 6. Logic sử lý.
* __Detection__: Camera thu hình ảnh -> YOLOv8 xử lý.
* __Threshold__: Chỉ chấp nhận kết quả có độ tin cậy > 0.50.
* __Debounce (Chống spam)__:
    * Hệ thống sẽ không gửi request liên tục cho cùng một biển báo.
    * Khoảng cách giữa 2 lần gửi cho cùng 1 loại biển là 4.0 giây.
* __Audio__: Đồng thời với việc gửi API, Client sẽ phát file .mp3 tương ứng với ID biển báo ngay lập tức qua loa của thiết bị.

### 7. Cách sử dụng luồng video cho trang web HTML khác thông qua thẻ img: 
``<img src="http://localhost:5000/video_feed" style="width: 640px; height: 480px;" />``

### 8. Yêu cầu cài đặt (Dành cho Dev muốn chạy thử).
* Để chạy client giả lập hoặc test luồng dữ liệu:
    * Cài đặt Python 3.9+
    * Cài đặt thư viện:
``pip install opencv-python pygame requests ultralytics flask``
