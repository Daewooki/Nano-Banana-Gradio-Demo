import gradio as gr
from google import genai
from PIL import Image
from io import BytesIO
import base64
import logging
from datetime import datetime
import numpy as np

client = genai.Client()

# 로깅 설정
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('nano_banana_usage.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def validate_image(image):
    """이미지 유효성 검사"""
    if image is None:
        return False, "이미지가 없습니다."
    
    # 지원되는 포맷 확인 (더 유연하게)
    supported_formats = ['JPEG', 'JPG', 'PNG', 'WEBP', 'BMP', 'TIFF', 'GIF']
    image_format = getattr(image, 'format', 'Unknown')
    
    # 디버그 로그 추가
    logger.info(f"이미지 포맷 감지: {image_format}")
    
    # 포맷 검사를 더 관대하게 처리
    if image_format != 'Unknown' and image_format not in supported_formats:
        # 일부 특수한 경우 허용 (예: None이거나 알 수 없는 포맷이지만 PIL이 읽을 수 있는 경우)
        try:
            # 이미지를 실제로 처리해볼 수 있는지 테스트
            test_size = image.size
            test_mode = image.mode
            logger.info(f"포맷이 {image_format}이지만 이미지 처리 가능 - 크기: {test_size}, 모드: {test_mode}")
        except Exception as e:
            return False, f"지원되지 않는 이미지 포맷입니다. 감지된 포맷: {image_format}, 지원 포맷: {', '.join(supported_formats)}"
    
    # 이미지 크기 확인
    width, height = image.size
    max_dimension = 4096  # 최대 허용 크기
    min_dimension = 32    # 최소 허용 크기
    
    if width > max_dimension or height > max_dimension:
        return False, f"이미지가 너무 큽니다. 최대 크기: {max_dimension}x{max_dimension}px"
    
    if width < min_dimension or height < min_dimension:
        return False, f"이미지가 너무 작습니다. 최소 크기: {min_dimension}x{min_dimension}px"
    
    # 파일 크기 추정 (대략적)
    estimated_size = width * height * 3  # RGB 기준
    max_file_size = 20 * 1024 * 1024  # 20MB
    
    if estimated_size > max_file_size:
        return False, f"이미지 파일이 너무 큽니다. 크기를 줄여주세요."
    
    return True, "이미지가 유효합니다."

def preprocess_image(image):
    """이미지 전처리: 크기 조정 및 포맷 최적화"""
    if image is None:
        return None, "이미지가 없습니다."
    
    # 이미지 유효성 검사
    is_valid, message = validate_image(image)
    if not is_valid:
        return None, message
    
    logger.info(f"원본 이미지 정보 - 크기: {image.size}, 모드: {image.mode}, 포맷: {getattr(image, 'format', 'Unknown')}")
    
    # WebP 및 기타 포맷 지원
    if hasattr(image, 'format'):
        logger.info(f"이미지 포맷: {image.format}")
    
    # 이미지 크기 확인 및 조정
    max_size = 1024  # 최대 크기 제한
    if max(image.size) > max_size:
        # 비율 유지하면서 크기 조정
        ratio = max_size / max(image.size)
        new_size = tuple(int(dim * ratio) for dim in image.size)
        image = image.resize(new_size, Image.Resampling.LANCZOS)
        logger.info(f"이미지 크기 조정: {image.size}")
    
    # RGB 모드로 변환 (RGBA, WebP, 기타 모드 처리)
    if image.mode != 'RGB':
        if image.mode in ['RGBA', 'LA']:
            # 투명 배경을 흰색으로 변환
            background = Image.new('RGB', image.size, (255, 255, 255))
            if image.mode == 'RGBA':
                background.paste(image, mask=image.split()[-1])
            else:  # LA (Luminance + Alpha)
                background.paste(image, mask=image.split()[-1])
            image = background
            logger.info(f"투명 배경 처리 완료")
        else:
            # 다른 모드들 (P, L, CMYK 등)
            image = image.convert('RGB')
        logger.info(f"이미지 모드 변환: RGB")
    
    return image, "이미지 전처리 완료"

def edit_image(image, prompt, request: gr.Request):
    # 사용자 정보 로깅
    client_ip = request.client.host if request.client else "Unknown"
    user_agent = request.headers.get("user-agent", "Unknown")
    
    logger.info(f"이미지 편집 요청 - IP: {client_ip}, 프롬프트: '{prompt[:50]}...', User-Agent: {user_agent}")
    
    # 이미지 전처리
    processed_image, preprocess_message = preprocess_image(image)
    if processed_image is None:
        logger.error(f"이미지 전처리 실패 - IP: {client_ip}, 이유: {preprocess_message}")
        return None, f"❌ {preprocess_message}"
    
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash-image-preview",
            contents=[prompt, processed_image],
        )
        
        if response.candidates[0].finish_reason.name == 'PROHIBITED_CONTENT':
            logger.warning(f"콘텐츠 차단 - IP: {client_ip}, 프롬프트: '{prompt[:50]}...'")
            return None, "Content blocked by safety filters"
        elif response.candidates[0].content is None:
            logger.warning(f"콘텐츠 생성 실패 - IP: {client_ip}, 이유: {response.candidates[0].finish_reason.name}")
            return None, f"No content generated: {response.candidates[0].finish_reason.name}"
        
        # API 응답 구조 디버깅
        logger.info(f"API 응답 분석 - IP: {client_ip}")
        logger.info(f"Parts 개수: {len(response.candidates[0].content.parts)}")
        
        # 이미지가 있는지 먼저 확인
        has_image = False
        text_response = ""
        
        for i, part in enumerate(response.candidates[0].content.parts):
            logger.info(f"Part {i}: inline_data={part.inline_data is not None}, text={hasattr(part, 'text') and part.text is not None}")
            
            if part.inline_data is not None:
                has_image = True
                try:
                    # Base64로 인코딩된 데이터를 디코딩
                    image_data = base64.b64decode(part.inline_data.data)
                    logger.info(f"이미지 생성 성공 - IP: {client_ip}, 데이터 크기: {len(image_data)} bytes")
                    return Image.open(BytesIO(image_data)), f"✅ 이미지 생성 완료! ({preprocess_message})"
                except Exception as e:
                    logger.error(f"이미지 처리 오류 - IP: {client_ip}, 오류: {str(e)}")
                    return None, f"❌ 이미지 데이터 처리 오류: {str(e)}"
            elif hasattr(part, 'text') and part.text:
                text_response += part.text
                logger.info(f"텍스트 응답 받음 - IP: {client_ip}: {part.text[:100]}...")
        
        # 이미지가 없고 텍스트만 있는 경우
        if not has_image and text_response:
            logger.warning(f"API가 이미지 대신 텍스트만 반환 - IP: {client_ip}")
            return None, f"❌ API가 이미지를 생성하지 못했습니다.\n응답: {text_response[:200]}...\n\n💡 다른 프롬프트를 시도해보세요."
        
        logger.warning(f"응답에서 이미지를 찾을 수 없음 - IP: {client_ip}")
        return None, "❌ API에서 이미지를 생성하지 못했습니다. 다른 프롬프트를 시도해보세요."
        
    except Exception as e:
        logger.error(f"API 호출 오류 - IP: {client_ip}, 오류: {str(e)}")
        return None, f"API 호출 중 오류가 발생했습니다: {str(e)}"

# Blocks를 사용하여 더 복잡한 UI 구성
with gr.Blocks(title="나노 - 빠나나!") as app:
    gr.Markdown("# 나노 - 빠나나!")
    gr.Markdown("⚠️ **주의**: 폭력적이거나 부적절한 프롬프트는 Safety 필터에 의해 차단될 수 있습니다. 다른 프롬프트를 시도해보세요.")
    gr.Markdown("⚠️ **주의**: 이미지 사이즈가 크거나 작으면 오류가 발생할 수 있습니다. 다른 이미지도 넣어보세요.")
    gr.Markdown("⚠️ **주의**: 지원되는 포맷은 JPEG, JPG, PNG, WEBP, BMP, TIFF, GIF 입니다.")
    gr.Markdown("⚠️ **주의**: 큐 사이즈가 10이라 한꺼번에 많은 요청이 있으면 에러가 발생할 수 있습니다. 잠시 후에 다시 시도해보세요.")
    
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Upload Image")
            prompt_input = gr.Textbox(label="Edit Prompt", value="사진의 인물을 피규어로 만들어주세요. 피규어는 옷을 입고 있어야 합니다.")
            with gr.Row():
                generate_btn = gr.Button("이미지 편집하기", variant="primary")
                clear_btn = gr.Button("🗑️ 초기화", variant="secondary")
        
        with gr.Column():
            output_image = gr.Image(label="Edited Image")
            copy_btn = gr.Button("🔄 결과 이미지를 입력으로 이동", variant="secondary")
            status_output = gr.Textbox(label="Status")
    
    # 이미지 편집 기능
    generate_btn.click(
        fn=edit_image,
        inputs=[input_image, prompt_input],
        outputs=[output_image, status_output]
    )
    
    # 결과 이미지를 입력으로 복사하는 기능 (메타데이터 보존)
    def copy_output_to_input(output_img):
        if output_img is not None:
            # 이미지를 새로운 PIL 이미지로 복사하여 메타데이터 문제 해결
            # numpy 배열로 변환 후 다시 PIL 이미지로 생성
            img_array = np.array(output_img)
            new_img = Image.fromarray(img_array, mode='RGB')
            
            # 포맷 정보를 명시적으로 설정
            new_img.format = 'PNG'  # 명시적으로 포맷 설정
            
            logger.info(f"이미지 복사 완료 - 크기: {new_img.size}, 모드: {new_img.mode}, 포맷: {new_img.format}")
            return new_img
        return None
    
    copy_btn.click(
        fn=copy_output_to_input,
        inputs=[output_image],
        outputs=[input_image]
    )
    
    # 초기화 기능
    def clear_all():
        return None, "사진의 인물을 피규어로 만들어주세요. 피규어는 옷을 입고 있어야 합니다.", None, ""
    
    clear_btn.click(
        fn=clear_all,
        inputs=[],
        outputs=[input_image, prompt_input, output_image, status_output]
    )

if __name__ == "__main__":
    # Docker 환경에서 API 스키마 생성 오류 방지
    import os
    if os.getenv("DOCKER_ENV"):
        # Docker 환경에서는 API 문서 생성 비활성화
        app.launch(
            server_name="0.0.0.0", 
            server_port=7860, 
            share=False,
            show_api=False,  # API 문서 생성 비활성화
            show_error=True
        )
    else:
        app.launch(server_name="0.0.0.0", server_port=7860)