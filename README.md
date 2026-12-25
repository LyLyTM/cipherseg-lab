# cipherseg-lab

Phòng thí nghiệm mô phỏng exact cho bài toán **phân đoạn + giải mã đồng thời**
mật mã thay thế không có ranh giới giữa các phần tử mã, lấy cảm hứng từ
abstract của Prabal Gupta, *Unsupervised Joint Segmentation and Decipherment
of Substitution Ciphers* (arXiv:2612.38874, nộp 23/12/2026,
https://arxiv.org/abs/2612.38874).

> Chỉ đọc abstract nên lab **không tái lập** phương pháp EM, bảy bản mã lịch
> sử hay thư Cosimo I de' Medici của tác giả. Mô hình dưới đây tự định nghĩa
> tường minh ở quy mô đồ chơi để đo được bằng posterior exact.

## Mô hình lab

- Văn bản rõ: chuỗi trên bảng chữ cái 4 ký tự `abcd`, chấm điểm bằng mô hình
  ngôn ngữ Markov bậc 1 (bigram) xác suất hữu tỉ, có xác suất kết thúc EOS.
- Mật mã gồm 5 phần tử; mỗi phần tử có một *codeword* trên bảng chữ số
  (`1, 12, 2, 23, 3` — không prefix-free, nên phân đoạn mơ hồ) và một *nghĩa*:
  chuỗi văn bản rõ dài 0 (null), 1 (chữ) hoặc 2 (digraph). Nhiều phần tử có
  thể cùng nghĩa (homophone). Khoá là phép gán một đa tập nghĩa cố định cho
  các phần tử; bản mã là nối các codeword **không ranh giới**.
- Posterior exact trên khoá: liệt kê mọi khoá phân biệt (120 khoá cho cấu
  hình 5 phần tử, 720 cho cấu hình đầy đủ 6 phần tử null+digraph) và cộng
  evidence trên mọi cách phân đoạn bằng DP forward (trạng thái = vị trí +
  chữ cuối), kiểm chứng chéo với liệt kê parse và số học `Fraction` exact.
- Evidence gồm **trọng số lựa chọn mã hoá**: mỗi lần dùng phần tử null nặng
  `enc_null`, digraph nặng `enc_digraph`, nghĩa có `h` homophone nặng `1/h`.
  Thiếu thừa số này (và EOS) thì evidence ưu tiên sai các parse giải mã ra
  ít chữ hơn và khối lượng posterior của khoá thật sụp về 0 khi văn bản dài
  — lỗi này đã bị bắt và sửa trong quá trình dựng lab.
- EM có điều chuẩn: ma trận khoá mềm `theta[phần tử][nghĩa]`, bước E exact
  trên khoá+parse, bước M với prior Dirichlet(alpha), nhiều lần khởi động lại.

## Phát hiện chính (benchmark 10 bảng, seed cố định, ~72 giây)

- **Mơ hồ phân đoạn bùng nổ**: bản mã 40 chữ với codeword chồng lấp có trung
  vị 9,4×10⁶ cách parse (max 3,1×10⁹); codeword prefix-free hoặc toàn độ dài
  1 thì đúng 1 cách parse.
- **Joint đuổi kịp oracle khi văn bản đủ dài**: mật mã null, exact-key joint
  so oracle-phân-đoạn: L=80 là 0,50 so 0,75 (khối lượng khoá thật 0,512 so
  0,743), L=160 cả hai 1,00 (0,913 so 0,980). Nhưng độ giống văn bản rõ
  (Viterbi, edit similarity) bão hoà ở ~0,83 ngay cả khi khoá đúng tuyệt đối
  — mơ hồ parse còn lại không mất đi cùng khoá.
- **Digraph khó nhất, homophone dễ nhất**: L=160 exact-key homophone 1,00,
  null 1,00, digraph chỉ 0,17. Tỉ lệ dùng digraph tăng đơn điệu làm hại:
  p=0 exact 0,67 (phần tử digraph không xuất hiện vẫn suy ra được bằng loại
  trừ) xuống p=1 exact 0,08, khối lượng khoá thật 0,676 → 0,046.
- **Khớp tham số mã hoá quan trọng hơn tỉ lệ null**: p_null thật 0,5 với
  `enc_null` khớp vẫn exact 0,42; giữ cố định `enc_null=0,1` thì exact sụp
  0,00 ngay từ p_null=0,3. Mô hình sai đặc tả (không có null) cũng exact 0,00
  dù độ giống văn bản chỉ tụt 0,65 → 0,56.
- **Chất lượng LM là trần**: suy luận bằng LM unigram hoặc LM đối xứng cho
  exact 0,00 (LM đối xứng: khoá không nhận dạng được về nguyên tắc); LM lệch
  corpus mạnh (nhiễu lognormal s≥0,7) cũng exact 0,00; dữ liệu từ LM bất đối
  xứng mạnh khôi phục tốt hơn hẳn (key_acc 0,82 so 0,65 tại L=80).
- **EM = MAP exact khi đủ restart**: L=40, EM 1 restart thua MAP exact
  (key_acc 0,58 so 0,73), 6 restart trùng MAP exact ở mọi alpha thử
  (0,2/1/3); alpha lớn (3) chỉ giúp trường hợp 1 restart (0,68).
- **Chồng lấp codeword quyết định độ khó**: prefix-free cho đúng số của
  oracle (key_acc 0,85) và letter 0,88 cao hơn oracle-phân-đoạn 0,72;
  chồng lấp nặng (`1,11,111,2,22`) tụt exact 0,50 → 0,33.
- **Posterior hiệu chuẩn tốt**: khối lượng trung bình trên khoá thật bám tỉ
  lệ exact theo L (0,061/0,05 tại L=20; 0,456/0,50 tại L=80; 0,895/1,00 tại
  L=160), so mức uniform 0,0083.

## Chạy

```bash
python3 -m unittest discover -s tests   # 20 test, ~12 giây
python3 -m benchmarks.bench             # 10 bảng, ~72 giây
```

Thư viện chuẩn thuần, không phụ thuộc ngoài.

## English summary

Exact toy lab for joint segmentation + decipherment of unsegmented
substitution ciphers (inspired by the abstract of arXiv:2612.38874; the
author's method and historical ciphers are not reproduced). A 4-letter
Markov language model, 5 cipher elements with overlapping codewords and
null/digraph/homophone meanings, exact posterior over all keys via forward
DP over parses (cross-checked against parse enumeration in exact rational
arithmetic), and regularized EM with a Dirichlet prior. Findings: parse
ambiguity explodes (median ~10^7 parses at 40 letters); joint inference
catches up with oracle segmentation by 160 letters but plaintext similarity
saturates ~0.83; digraphs are hardest, homophones easiest; matching the
encoding-weight parameter matters more than the null rate itself;
misspecified models and weak/mismatched language models collapse exact key
recovery to zero; EM matches exact MAP given enough restarts.

## Giấy phép

MIT — xem `LICENSE`.
