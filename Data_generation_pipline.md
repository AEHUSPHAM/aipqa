# 数据构造代码使用文档

1 代码构成：

+ 本代码主要功能能够达到对单个minerufile 文件夹进行处理，输出对应文档的图文结合的带有负样例的quotes数据集
+ 主函数 main_pipline.py 其中是主要的构造流程通道，每一步的主要参数控制可以再这个定义的主函数内的相关参数进行更改

+ 工具函数包括：
  + Pipline_tools.py 这里包含了一些基本的使用工具
  + Tools_api_generation.py这里包含了使用api进行调用，传入页面截图，相关图片，让模型产生图文结合的问题以及回答的所有相关函数，其中api key的更改在这个文件中进行定义
  + Tools_api_evidence.py 这里包含了使用api进行调用，传入问题，回答，textquotes进行证据选择，返回图文结合的内容的相关调用
  + Tools_quotes.py 这里包含了对生成内容的处理，主要是在形成quotes，以及添加负样例，统一格式等内容
  + Tools_select_method.py 这里包含了主要的两个筛选处理函数，第一个函数是对第一步产生的图文结合内容进行筛选处理，第二个函数是对证据选择返回的内容进行筛选处理

2 数据构造流程：

+ 拿到 minerufile文件以及包含图片描述的content_list.jsonl 文件，进行页面的筛选，筛选出适合构造问题的页面，组成单页list，之后在组合成多页list
+ 生成对应页面的截图，收集页面对应的图片，结合prompt对模型进行调用，因为单页以及多页的调用是不同的prompt，所以先对单页调用，在对多页进行调用 ，生成汇总的initial_jsonl文件
+ 对initial_jsonl 文件进行筛选处理，统一格式，返回 select_jsonl
+ 依据select_jsonl, 拿到本页面的所有text 统一输入模型进行api调用，进行证据选择 得到对应的 evidence_jsonl 文件
+ 依靠evidence_jsonl 文件以及select_jsonl文件，进行筛选处理，统一格式得到初步的initial_jsonl文件
+ 对initial 进行quotes的处理，对所有图片进行重新命名，进行gold_quotes的搭建选择，依据gold_quotes 进行模态类别判断，生成positive_quotes 文件，保存图片前后命名的path_record.json文件
+ 对positive文件进行处理，构建补充负样例，重命名后统一格式生成为最终该文档的 quotes文件

3 main_pipline代码使用：

```python
file_path='testdata/2020.sltu-1.28'  #进行调用
initial_jsonl = "testoutcome/2020.sltu-1.28_initial.jsonl"
generation_data(file_path,initial_jsonl)
```

这里只需要

+ mineru文件夹的路径（其中已经包含含有图片描述的conten_list.jsonl文件）
+ 定义输出初步的initial_jsonl文件路径

即可调用 generation_data 函数，最终会在initial_jsonl 文件的相同文件夹生成最终带有后缀quotes_{quotes数量}的jsonl文件，如 [mi_phone_quotes15.jsonl]   [C18-1182_quotes15.jsonl] 



4代码详解：



```    python

    ''' 首先进行minerufile整合，这里需要整体的contentlist文件，可以通过minerufile以及qwen的部署转换服务得到'''

def generation_data(file_path,initial_jsonl):
    doc_name = os.path.basename(file_path)# 获取文件名 作为后续参数传递
    for filename in os.listdir(file_path):
        if filename.endswith('content_list.jsonl'):
            content_list_path = os.path.join(file_path, filename)
            if not os.path.exists(content_list_path):
                print(f'content_list_file {content_list_path} do not exist')
        elif filename.endswith('images'):
            images_path = os.path.join(file_path, filename)
            if not os.path.exists(images_path):
                print(f'images_path_file {images_path} do not exist')
    content_list_data = load_jsonl(content_list_path) # 得到contentlistdata 作为后续参数传递

    '''从contentlist 抽取合适的页面'''

    single_pages, multi_pages = filter_page(doc_name,content_list_data)
    #抽取方法可以在pipline_tools 中filter_page 进行定义 

    '''根据筛选页面准备相关传输数据'''
    generate_screenshots(doc_name,file_path,single_pages)

    '''对d单页面进行api调用生成结果'''
    page_list =single_pages
    PROMPT_PATH = "prompt_bank/promptnew_single.txt"# 这里是对应的prompt路径


    model = "gpt-4o"# 可以选择模型
    TEMPERATURE = 0.7# 在这里进行更改生成的temperature
    maxretries = 5  # 这里定义每次调用最多尝试的次数
    timeout = 35  # 这里定义每次调用不成功最多等待的时间，否则就进行下一次尝试
    print('开始对单页进行api调用生成')

    whole_process(
        file_path=file_path,
        page_list=page_list,  
        prompt_path=PROMPT_PATH,
        output_jsonlpath=initial_jsonl,
        model=model,
        temperature=TEMPERATURE,
        max_retries=maxretries,
        timeout=timeout
    )# 这个调用函数详情可以在Tools
    '''对多页面问题进行调用生成回答'''
    page_list=multi_pages
    PROMPT_PATH = "prompt_bank/promptnew_multi.txt"# 这里是多页的prompt的路径
    print('开始对多页问题进行api调用生成')
    whole_process(
        file_path=file_path,
        page_list=page_list,  
        prompt_path=PROMPT_PATH,
        output_jsonlpath=initial_jsonl,
        model=model,
        temperature=TEMPERATURE,
        max_retries=maxretries,
        timeout=timeout
    )


    '''对得到的结果进行汇总筛选转变格式'''
    select_jsonl = re.sub(r'_initial\.jsonl$', '_select.jsonl', initial_jsonl)# 定义筛选过后的输出文件路径
    select_change_format(content_list_data, initial_jsonl, select_jsonl)

    '''准备材料进行 api的quotes选择生成'''
    print('开始进行api的证据选择调用')

    evidence_jsonl = re.sub(r'_initial\.jsonl$', '_evidence.jsonl', initial_jsonl)#定义输出的结果jsonl路径
    prompt_template_path = "prompt_bank/prompt_evidence_text_citing.txt"#证据选择的prompt路径
    temperture = 0.7#证据选择的参数设置
    timeout = 40#证据选择的每次最多调用等待时间
    max_retries = 3#证据选择每条的最多尝试次数
    maxlimit = 8# 在生成证据的quotes时，每个page页面最多选的textlist条数
    whole_process_evidence(select_jsonl, prompt_template_path, content_list_data, evidence_jsonl, temperture, timeout,
                           max_retries, maxlimit)

    ''' 对生成jsonl进行筛选 出来 这里进行筛选的依据有 是否全部插入，是否未插入的，文字度匹配率进行筛选'''
    quotes_initial=re.sub(r'_initial.jsonl', '_initial_quotes.jsonl', initial_jsonl)# 定义输出 初步quotes文件路径
    ratio=0.9 # 相似度判定，这里是指证据选择插入后生成的interleaved_answer 与原本的interleaved_answer 的相似程度，低于次比例的条目会被筛选出去
    clean_select_evidence(select_jsonl, file_path, evidence_jsonl, quotes_initial,ratio)

    '''quotes 搭建'''
    quotes_positive = re.sub(r'_initial_quotes.jsonl', '_positive_quotes.jsonl', quotes_initial)#定义输出的positive_quotes路径
    rename_image_positive(file_path, content_list_data, quotes_initial, quotes_positive)


    '''构建负样例'''
    image_number = 5  # 图片样例的总数
    text_number = 10  #text样例的总数
    number = image_number + text_number
    quotes_number = re.sub(r'_initial_quotes.jsonl', f'_quotes{number}.jsonl', quotes_initial)# 定义最终的quotes输出路径
    addquotes_rename(quotes_positive, file_path, quotes_number, image_number, text_number)   ```
```















